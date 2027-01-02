//! `Library`, `Function`, `FunctionInfo`, and function-constant values.
//!
//! A [`Library`] owns the loaded bytes, split at load into one allocation per module and one of
//! everything else, and a function table; a [`Function`] holds the table, its own module's
//! allocation and its index, so it keeps no other module of its library. Neither retains decoded
//! AIR: each compile decodes, lowers, and drops it.
//!
//! - [`Library::parse`] accepts a metallib, a bitcode wrapper, or a raw bitcode module. A
//!   metallib's table comes from its container tags (every function `HASH` is verified, linear in
//!   the input, but a Core Image kernel library's, which Apple's toolchain does not write as its
//!   module's SHA-256: that digest is computed instead); its bitcode and AIR metadata are decoded
//!   only when a function is compiled.
//! - A wrapper or raw module ([`Library::from_air`]) is one bitcode module that may hold several
//!   entry points. Enumerating them needs the module's AIR metadata, so construction decodes the
//!   module once under the standard budget and records **every** entry.
//!
//! Selecting a function by name is Metal's `newFunctionWithName:` contract, not a name-keyed
//! heuristic.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::{Arc, Weak};

use crate::air::abi::Stage as AbiStage;
use crate::air::container::{self, ContainerConstant, Library as Container, LibraryFunction};
pub use crate::air::container::{FunctionStage, LibraryType};
use crate::air::error::{ContainerError, InputError, InputErrorKind, Location};
use crate::bind::{ArgumentBufferLayout, ArgumentLayoutError};
use crate::budget::{Budget, Meter};
use crate::cache::Hash256;
use crate::error::{invariant, DescriptorError, DiagName, Error, Feature, Unsupported};
use crate::metal;
use crate::reflection::{
    FunctionConstant as ReflectedConstant, FunctionProperties, FunctionReflection,
    StitchableReflection,
};

/// A metallib, bitcode wrapper, or raw bitcode module, as owned bytes with its function table.
/// Cheap to clone; `Send + Sync`.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Library(Arc<LibraryInner>);

/// The loaded bytes, split at load: each module in an allocation of its own, which every
/// [`Function`] over it shares, and every other byte in one more, which only the library keeps.
#[derive(Debug, PartialEq, Eq)]
struct LibraryInner {
    /// The table, which every function of the library shares.
    table: Arc<Table>,
    /// Every loaded byte outside the modules (a metallib's header, function list, metadata, other
    /// sections and padding), in order.
    rest: Box<[u8]>,
    /// Each module with its offset in the loaded bytes, ascending and disjoint: one allocation for
    /// each run of bitcode one or more functions' modules cover, so functions over one module
    /// share one.
    modules: Vec<(usize, Arc<Held>)>,
}

/// One module's allocation, and what a [`Function`] over it keeps with it: the library's table,
/// and the library weakly.
#[derive(Debug)]
struct Held {
    bytes: Box<[u8]>,
    table: Arc<Table>,
    library: Weak<LibraryInner>,
}

/// Two modules are equal where their bytes are: a library compares its table itself.
impl PartialEq for Held {
    fn eq(&self, other: &Held) -> bool {
        self.bytes == other.bytes
    }
}

impl Eq for Held {}

/// What every function of a library shares: the library's content hash, its function table and
/// what a metallib says of dynamic libraries.
#[derive(Debug, PartialEq, Eq)]
struct Table {
    content_hash: Hash256,
    functions: Vec<FunctionEntry>,
    /// What a metallib says of dynamic libraries; a bare module says nothing.
    dynamic: Dynamic,
}

/// A library's type, install name, dependencies, and (a dynamic library's) module.
#[derive(Debug, PartialEq, Eq)]
struct Dynamic {
    library_type: LibraryType,
    /// `HDYN`'s `NAME`, kept for a dynamic library only.
    install_name: Option<String>,
    /// `HDYN`'s `DYNL`s, in link order.
    dependencies: Vec<String>,
    /// A dynamic library's module: its allocation's index in the library's modules, and its range
    /// in that allocation.
    module: Option<(usize, Range<usize>)>,
}

impl Dynamic {
    /// An executable library naming no dynamic library: a bare module, which has no container to
    /// name one.
    fn none() -> Dynamic {
        Dynamic {
            library_type: LibraryType::Executable,
            install_name: None,
            dependencies: Vec::new(),
            module: None,
        }
    }
}

/// One row of the function table.
#[derive(Debug, PartialEq, Eq)]
struct FunctionEntry {
    name: String,
    stage: FunctionStage,
    air_hash: Hash256,
    constants: Vec<FunctionConstant>,
    /// The index in the library's modules of the allocation holding the function's bitcode (a
    /// metallib function's wrapped module, or the whole module of a wrapper or raw input).
    module: usize,
    /// The function's bitcode in that allocation.
    bitcode: Range<usize>,
    source: EntrySource,
    /// A post-tessellation vertex function: a metallib function with a `TESS` tag (its
    /// `patchType`), a module's vertex entry with `air.patch` metadata.
    post_tessellation: bool,
}

/// Where an entry's AIR comes from, with what its compile needs besides the bitcode.
#[derive(Debug, PartialEq, Eq)]
enum EntrySource {
    /// A metallib function: its container metadata, which compile cross-checks against the
    /// decoded AIR metadata (`AirAbi::check_container`).
    Metallib(MetallibTags),
    /// Entry `index` of the module's AIR metadata (`AirAbi::entries` order).
    Module { index: u32 },
    /// Visible function `index` the module exports (`!air.visible`, `AirAbi::visible_functions`
    /// order): linked into pipelines, never compiled as a stage.
    Visible { index: u32 },
    /// Intersection function `index` of the module (`!air.intersection`,
    /// `AirAbi::intersection_functions` order): a function an intersection function table holds,
    /// never compiled as a stage.
    Intersection { index: u32 },
}

/// The container tags of a metallib function that its compile cross-checks, and those Metal
/// answers the function's reflection and properties from.
#[derive(Debug, PartialEq, Eq)]
struct MetallibTags {
    air_version: (u16, u16),
    language_version: (u16, u16),
    /// `CNST`: (name, raw `MTLDataType`, index, raw flags).
    constants: Vec<(String, u8, u16, u8)>,
    /// Whether the function carries an `RFLT` tag: the reflection Metal's library answers from,
    /// which the compiler driver writes and `metallib` of `.air` files does not.
    reflection: bool,
    /// `VATT`: each attribute's name and packed index and flags.
    vertex_attributes: Vec<(String, u16)>,
    /// `VATY`: each attribute's raw `MTLDataType`.
    vertex_attribute_types: Vec<u8>,
    /// `TESS`, raw: a post-tessellation vertex function's patch.
    tessellation: Option<Box<[u8]>>,
}

impl Library {
    /// Parse a metallib, a bitcode wrapper (`0x0b17c0de`), or a raw bitcode module. A metallib is
    /// parsed from its container tags alone (no bitcode is decoded); a wrapper or raw module is
    /// decoded once to enumerate its entry points, as [`Library::from_air`]. A universal file
    /// (Metal's own, or a Mach-O universal file) is the metallib its AIR slice holds: the library
    /// keeps and hashes that slice alone ([`Library::bytes`]), and its slices of GPU code are not
    /// read.
    pub fn parse(bytes: &[u8]) -> Result<Library, Error> {
        crate::pipeline::compile::guarded(|| {
            let (parsed, whole) = parse_hashed(bytes);
            match parsed? {
                Container::Metallib(ml) => from_metallib(&ml, whole),
                Container::Module(module) => from_module(bytes, module.hash),
            }
        })
    }

    /// Bare AIR bitcode (wrapper or raw) as a library of every entry point it declares, in the
    /// order of its AIR metadata (`!air.kernel`, `!air.vertex`, `!air.fragment`), then every
    /// visible function it exports (`!air.visible`, [`FunctionStage::Visible`]), which a pipeline
    /// links (`FunctionDescriptor::linked`), then every intersection function
    /// (`!air.intersection`, [`FunctionStage::Intersection`]), which is no stage: a pipeline of
    /// one is `Unsupported` (`Feature::Stage(6)`), as a metallib's is. Decodes the module once
    /// under the standard budget; nothing decoded is retained. A metallib is refused
    /// (`Container(BadMagic)`); [`Library::parse`] takes every form. A module that defines an
    /// intersection function with a resource, a ray payload or an argument a function constant
    /// gates is `Unsupported` (`Feature::Stage(6)`) whole, at that argument.
    pub fn from_air(bytes: &[u8]) -> Result<Library, Error> {
        crate::pipeline::compile::guarded(|| match container::parse(bytes)? {
            Container::Module(module) => from_module(bytes, module.hash),
            Container::Metallib(_) => Err(InputError::new(
                InputErrorKind::Container(ContainerError::BadMagic),
                Location::container(0),
            )
            .into()),
        })
    }

    /// A metallib as a library, parsed from its container tags alone, as [`Library::parse`]
    /// parses one. Bare AIR bitcode (wrapper or raw) is refused (`Container(BadMagic)`), as
    /// Metal's `newLibraryWithData:error:` refuses it, alike with any other bytes that are no
    /// metallib; [`Library::parse`] and [`Library::from_air`] take it.
    pub fn from_metallib(bytes: &[u8]) -> Result<Library, Error> {
        crate::pipeline::compile::guarded(|| {
            let (parsed, whole) = parse_hashed(bytes);
            match parsed? {
                Container::Metallib(ml) => from_metallib(&ml, whole),
                Container::Module(_) => Err(InputError::new(
                    InputErrorKind::Container(ContainerError::BadMagic),
                    Location::container(0),
                )
                .into()),
            }
        })
    }

    /// The container bytes the library was parsed from (of a universal file, its AIR slice), equal
    /// to them byte for byte: assembled on each call, as the library keeps each module in an
    /// allocation of its own, which its functions share, and the other bytes in one more.
    pub fn bytes(&self) -> Vec<u8> {
        let inner = &self.0;
        let modules: usize = inner.modules.iter().map(|(_, m)| m.bytes.len()).sum();
        let mut bytes = Vec::with_capacity(inner.rest.len() + modules);
        let mut rest = &inner.rest[..];
        for (at, module) in &inner.modules {
            let (before, after) = rest.split_at(at.saturating_sub(bytes.len()).min(rest.len()));
            bytes.extend_from_slice(before);
            bytes.extend_from_slice(&module.bytes);
            rest = after;
        }
        bytes.extend_from_slice(rest);
        bytes
    }

    /// SHA-256 of [`Library::bytes`].
    pub fn content_hash(&self) -> &Hash256 {
        &self.0.table.content_hash
    }

    /// The number of functions in the table.
    pub fn len(&self) -> u32 {
        self.0.table.len()
    }

    /// Whether the table is empty.
    pub fn is_empty(&self) -> bool {
        self.0.table.functions.is_empty()
    }

    /// Every function, in table order.
    pub fn functions(&self) -> impl Iterator<Item = FunctionInfo<'_>> {
        self.0.table.functions.iter().map(FunctionEntry::info)
    }

    /// The function named `name` (`newFunctionWithName:`). No match is
    /// `InvalidDescriptor(EntryNotFound)`; more than one is `InvalidDescriptor(AmbiguousEntry)`.
    pub fn function(&self, name: &str) -> Result<Function, Error> {
        let mut found = (0u32..)
            .zip(&self.0.table.functions)
            .filter(|(_, f)| f.name == name);
        match (found.next(), found.next()) {
            (Some((index, _)), None) => self.function_of(index),
            (Some(_), Some(_)) => Err(Error::InvalidDescriptor(DescriptorError::AmbiguousEntry {
                requested: DiagName::new(name),
            })),
            (None, _) => Err(self.not_found(DiagName::new(name))),
        }
    }

    /// The function at `index` in the table.
    pub fn function_at(&self, index: u32) -> Result<Function, Error> {
        match self.0.table.entry(index) {
            Some(_) => self.function_of(index),
            None => Err(self.not_found(DiagName::new(format!("#{index}")))),
        }
    }

    /// The function at `index`, which is in the table: its module's allocation, which holds the
    /// table and the library, weakly.
    fn function_of(&self, index: u32) -> Result<Function, Error> {
        let module = (self.0.table.entry(index))
            .and_then(|e| self.0.modules.get(e.module))
            .ok_or_else(|| invariant("a function's module outside its library"))?;
        Ok(Function {
            module: Arc::clone(&module.1),
            index,
        })
    }

    /// `MTLLibrary.type`: [`LibraryType::Dynamic`] for a metallib of file type 2 (a library
    /// [`DynamicLibrary::new`](crate::library::DynamicLibrary::new) takes), else
    /// [`LibraryType::Executable`]. A bare module is executable.
    pub fn library_type(&self) -> LibraryType {
        self.0.table.dynamic.library_type
    }

    /// `MTLLibrary.installName`: a dynamic library's install name, the name another library's
    /// dependency on it gives; `None` for an executable library.
    pub fn install_name(&self) -> Option<&str> {
        self.0.table.dynamic.install_name.as_deref()
    }

    /// The install names of the dynamic libraries this library was linked against
    /// (`MTLCompileOptions.libraries`), in link order: a pipeline stage searches the libraries
    /// they name, after its preloaded libraries, for the symbols the stage imports. Empty for a
    /// bare module, which has no container to name them.
    pub fn dependencies(&self) -> impl Iterator<Item = &str> {
        self.0.table.dependencies()
    }

    /// A dynamic library's module: the bitcode every function it exports shares.
    pub(crate) fn dynamic_module(&self) -> Option<&[u8]> {
        let (at, range) = self.0.table.dynamic.module.as_ref()?;
        self.0.modules.get(*at)?.1.bytes.get(range.clone())
    }

    fn not_found(&self, requested: DiagName) -> Error {
        Error::InvalidDescriptor(DescriptorError::EntryNotFound {
            requested,
            available: self.len(),
        })
    }

    /// The library of `bytes` (a metallib's, or its universal file's AIR slice, or a bare
    /// module's) with `content_hash`, `functions` and `dynamic`, whose modules are `bitcode`'s
    /// ranges (each function's, then the dynamic library's): each run of bytes the ranges cover
    /// in an allocation of its own, every other byte in one more.
    fn split(
        bytes: &[u8],
        content_hash: Hash256,
        functions: Vec<(FunctionEntry, Range<usize>)>,
        dynamic: (Dynamic, Option<Range<usize>>),
    ) -> Result<Library, Error> {
        let ranges = functions.iter().map(|(_, r)| r).chain(&dynamic.1);
        let mut runs: Vec<Range<usize>> = ranges.cloned().collect();
        runs.sort_by_key(|r| (r.start, r.end));
        // Overlapping ranges, and equal ones, are one run.
        let mut merged: Vec<Range<usize>> = Vec::with_capacity(runs.len());
        for r in runs {
            match merged.last_mut() {
                Some(last) if r.start < last.end || *last == r => last.end = last.end.max(r.end),
                _ => merged.push(r),
            }
        }
        let within = |r: &Range<usize>| -> Result<(usize, Range<usize>), Error> {
            let at = merged.partition_point(|m| m.end <= r.start && m.start < r.start);
            match merged.get(at) {
                Some(m) if m.start <= r.start && r.end <= m.end => {
                    Ok((at, r.start - m.start..r.end - m.start))
                }
                _ => Err(invariant("a module outside its run")),
            }
        };
        let mut table = Vec::with_capacity(functions.len());
        for (mut entry, range) in functions {
            (entry.module, entry.bitcode) = within(&range)?;
            table.push(entry);
        }
        let (mut dynamic, module) = dynamic;
        dynamic.module = module.as_ref().map(within).transpose()?;
        let mut rest = Vec::with_capacity(bytes.len());
        let mut runs = Vec::with_capacity(merged.len());
        let mut done = 0;
        for run in &merged {
            let module = bytes
                .get(run.clone())
                .ok_or_else(|| invariant("a module outside the loaded bytes"))?;
            rest.extend_from_slice(bytes.get(done..run.start).unwrap_or_default());
            runs.push((run.start, Box::from(module)));
            done = run.end;
        }
        rest.extend_from_slice(bytes.get(done..).unwrap_or_default());
        let table = Arc::new(Table {
            content_hash,
            functions: table,
            dynamic,
        });
        Ok(Library(Arc::new_cyclic(|library| LibraryInner {
            modules: (runs.into_iter())
                .map(|(at, bytes)| {
                    let table = Arc::clone(&table);
                    let library = Weak::clone(library);
                    (
                        at,
                        Arc::new(Held {
                            bytes,
                            table,
                            library,
                        }),
                    )
                })
                .collect(),
            table,
            rest: rest.into(),
        })))
    }
}

impl Table {
    /// The number of functions in the table.
    fn len(&self) -> u32 {
        u32::try_from(self.functions.len()).unwrap_or(u32::MAX)
    }

    fn entry(&self, index: u32) -> Option<&FunctionEntry> {
        usize::try_from(index)
            .ok()
            .and_then(|i| self.functions.get(i))
    }

    fn dependencies(&self) -> impl Iterator<Item = &str> {
        self.dynamic.dependencies.iter().map(String::as_str)
    }
}

/// The byte range of `part` inside `whole` (`part` is a subslice the container parser returned).
fn range_in(whole: &[u8], part: &[u8]) -> Result<Range<usize>, Error> {
    let start = (part.as_ptr() as usize).wrapping_sub(whole.as_ptr() as usize);
    match start.checked_add(part.len()) {
        Some(end)
            if whole
                .get(start..end)
                .is_some_and(|s| s.as_ptr() == part.as_ptr()) =>
        {
            Ok(start..end)
        }
        _ => Err(invariant("a container slice outside the container")),
    }
}

/// The least metallib whose content hash [`parse_hashed`] computes beside its parse. A metallib's
/// make took 0.92 ms per MB on a Ryzen 7 7840HS (14.6 MB in 13.5 ms, 1.8 MB in 1.7 ms), about half
/// of it this hash, so the overlap spares about 0.45 ms per MB: at 1 MiB some 0.47 ms, against 22
/// to 33 us at the median for a scoped thread's start and join on the same CPU. Measured with the
/// overlap: 14.6 MB in 8.1 to 9.3 ms. Below 1 MiB the path is the inline one: the parse, then the
/// hash.
pub(crate) const HASHED_BESIDE: usize = 1 << 20;

/// `bytes` parsed (`container::parse`), and, for a metallib of at least [`HASHED_BESIDE`] bytes
/// that is no universal file, the SHA-256 of `bytes`, its content hash, computed on a scoped
/// thread while the parse checks each function's `HASH` against its bitcode: a library's two
/// passes over its bytes then run side by side, not one after the other. `None` for any other
/// input, or where no thread could be started or the hash's thread panicked: its caller hashes
/// after the parse ([`from_metallib`]). A universal file's content is its AIR slice, which only
/// the parse finds.
fn parse_hashed(bytes: &[u8]) -> (Result<Container<'_>, Error>, Option<Hash256>) {
    if bytes.len() < HASHED_BESIDE || !bytes.starts_with(b"MTLB") {
        return (container::parse(bytes).map_err(Error::from), None);
    }
    std::thread::scope(|scope| {
        let whole = std::thread::Builder::new()
            .name("metal2vulkan-library-hash".to_owned())
            .spawn_scoped(scope, || container::sha256(bytes))
            .ok();
        let parsed = container::parse(bytes).map_err(Error::from);
        let whole = whole.and_then(|hashing| hashing.join().ok());
        if whole.is_some() {
            note_hashed_beside();
        }
        (parsed, whole)
    })
}

#[cfg(test)]
thread_local! {
    /// The parses on this thread whose content hash [`parse_hashed`] computed beside them, which
    /// `tests::library_hash_beside` reads.
    pub(crate) static HASHED_BESIDE_PARSES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Count a parse whose content hash [`parse_hashed`] computed beside it, where the tests read it.
fn note_hashed_beside() {
    #[cfg(test)]
    HASHED_BESIDE_PARSES.with(|n| n.set(n.get() + 1));
}

/// The library of the metallib `ml`, its content hash `whole` where [`parse_hashed`] computed it
/// over `ml`'s bytes, else computed here.
fn from_metallib(ml: &container::Metallib<'_>, whole: Option<Hash256>) -> Result<Library, Error> {
    let bytes = ml.bytes;
    let mut functions = Vec::with_capacity(ml.functions.len());
    for f in &ml.functions {
        let cnst = &f.public.constants;
        let entry = FunctionEntry {
            name: f.name.to_owned(),
            stage: f.stage,
            air_hash: f.hash,
            constants: cnst
                .iter()
                .map(|c| FunctionConstant {
                    name: c.name.to_owned(),
                    index: Some(u32::from(c.index)),
                    // A value outside the known set stays unknown: compile's container
                    // cross-check refuses that function, not the whole library.
                    ty: metal::DataType::try_from(u32::from(c.data_type)).ok(),
                })
                .collect(),
            // Placed by `Library::split`.
            module: 0,
            bitcode: 0..0,
            source: EntrySource::Metallib(MetallibTags {
                air_version: f.air_version,
                language_version: f.language_version,
                constants: cnst
                    .iter()
                    .map(|c| (c.name.to_owned(), c.data_type, c.index, c.flags))
                    .collect(),
                reflection: f.raw_tags.iter().any(|t| &t.fourcc == b"RFLT"),
                vertex_attributes: f
                    .public
                    .vertex_attributes
                    .iter()
                    .map(|a| (a.name.to_owned(), a.packed))
                    .collect(),
                vertex_attribute_types: f.public.vertex_attribute_types.clone(),
                tessellation: f
                    .raw_tags
                    .iter()
                    .find(|t| &t.fourcc == b"TESS")
                    .map(|t| t.bytes.into()),
            }),
            post_tessellation: f.raw_tags.iter().any(|t| &t.fourcc == b"TESS"),
        };
        functions.push((entry, range_in(bytes, f.bitcode)?));
    }
    let library_type = ml.library_type();
    let dynamic = Dynamic {
        library_type,
        install_name: match library_type {
            LibraryType::Dynamic => ml.linkage.install_name.map(str::to_owned),
            _ => None,
        },
        dependencies: ml
            .linkage
            .dependencies
            .iter()
            .map(|d| (*d).to_owned())
            .collect(),
        // Placed by `Library::split`.
        module: None,
    };
    let module = (ml.linkage.module)
        .map(|module| range_in(bytes, module))
        .transpose()?;
    let content_hash = whole.unwrap_or_else(|| container::sha256(bytes));
    Library::split(bytes, content_hash, functions, (dynamic, module))
}

fn from_module(bytes: &[u8], hash: Hash256) -> Result<Library, Error> {
    let mut m = Meter::new(&Budget::standard());
    let decoded = crate::air::decode(bytes, &mut m)?;
    let abi = &decoded.abi;
    // The metadata lists function constants per module, so every entry carries all of them. It
    // spells a constant's type only as an MSL name, so `ty` stays unknown.
    let constants: Vec<FunctionConstant> = abi
        .function_constants
        .iter()
        .map(|c| FunctionConstant {
            name: c.name.to_string(),
            index: Some(c.index),
            ty: c.data_type,
        })
        .collect();
    let mut functions = Vec::with_capacity(
        abi.entries.len() + abi.visible_functions.len() + abi.intersection_functions.len(),
    );
    for (index, e) in (0u32..).zip(&abi.entries) {
        let entry = FunctionEntry {
            name: e.name.to_string(),
            stage: match e.stage {
                AbiStage::Kernel { .. } => FunctionStage::Kernel,
                AbiStage::Vertex { .. } => FunctionStage::Vertex,
                AbiStage::Fragment { .. } => FunctionStage::Fragment,
                AbiStage::Object { .. } => FunctionStage::Object,
                AbiStage::Mesh { .. } => FunctionStage::Mesh,
            },
            air_hash: hash,
            constants: constants.clone(),
            // Placed by `Library::split`.
            module: 0,
            bitcode: 0..0,
            source: EntrySource::Module { index },
            post_tessellation: matches!(e.stage, AbiStage::Vertex { patch: Some(_) }),
        };
        functions.push((entry, 0..bytes.len()));
    }
    // The visible functions, then the intersection functions, by their symbol: the name a
    // visible-function reference and the linker know one by.
    let visible = (0u32..).zip(&abi.visible_functions).map(|(index, v)| {
        let source = EntrySource::Visible { index };
        (v.func, FunctionStage::Visible, source)
    });
    let intersection = (0u32..).zip(&abi.intersection_functions).map(|(index, i)| {
        let source = EntrySource::Intersection { index };
        (i.func, FunctionStage::Intersection, source)
    });
    for (func, stage, source) in visible.chain(intersection) {
        let symbol = decoded
            .module
            .func(func)
            .and_then(|f| decoded.module.symbols().get(f.name))
            .ok_or_else(|| invariant("a listed function outside its module"))?;
        let entry = FunctionEntry {
            name: String::from_utf8_lossy(symbol).into_owned(),
            stage,
            air_hash: hash,
            constants: constants.clone(),
            // Placed by `Library::split`.
            module: 0,
            bitcode: 0..0,
            source,
            post_tessellation: false,
        };
        functions.push((entry, 0..bytes.len()));
    }
    Library::split(bytes, hash, functions, (Dynamic::none(), None))
}

impl FunctionEntry {
    fn info(&self) -> FunctionInfo<'_> {
        FunctionInfo {
            name: &self.name,
            stage: self.stage,
            air_hash: self.air_hash,
            constants: &self.constants,
        }
    }
}

/// One function of a [`Library`]: the allocation of the function's own module, which holds the
/// library's function table and the library weakly, and its table index. Only [`Library::function`] and
/// [`Library::function_at`] make one, so the index is in the table. A function keeps no other
/// module of its library, and not the library: a holder of functions (a pipeline state) keeps
/// their modules alone once the library is released. Like Metal's `MTLFunction`, which names no
/// library.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct Function {
    module: Arc<Held>,
    index: u32,
}

/// Two functions are equal where their libraries' tables are (each table holds its library's
/// content hash) and their indices are.
impl PartialEq for Function {
    fn eq(&self, other: &Function) -> bool {
        let (a, b) = (&self.module.table, &other.module.table);
        self.index == other.index && (Arc::ptr_eq(a, b) || a == b)
    }
}

impl Eq for Function {}

impl Function {
    /// No Metal counterpart (`MTLFunction` names no library): the library the function belongs to
    /// while the library lives, held by a [`Library`] value somewhere; `None` once every one is
    /// dropped. A function does not keep its library: it keeps its own module
    /// ([`Function::bitcode`]) and the library's function table.
    pub fn library(&self) -> Option<Library> {
        self.module.library.upgrade().map(Library)
    }

    /// No Metal counterpart: the [`Library::content_hash`] of the function's library, which the
    /// function keeps with the library's table whether the library lives or not.
    pub fn library_content_hash(&self) -> &Hash256 {
        &self.module.table.content_hash
    }

    /// Which function it is, whatever holds it: its library's content hash and its index there.
    pub(crate) fn place(&self) -> (&Hash256, u32) {
        (&self.module.table.content_hash, self.index)
    }

    /// No Metal counterpart: the bitcode module that defines the function, as a pipeline links it.
    /// For a metallib's function, its own wrapped module (one module that other functions of the
    /// library may share, as a Core Image kernel library's do); for a function of a bare module (a
    /// bitcode wrapper or a raw module), that whole module; for a function a dynamic library
    /// exports, the library's one module. The function keeps these bytes whether its library lives
    /// or not.
    ///
    /// They are the guest's shader: a consumer treats a file written from them as guest data,
    /// never committed or sent anywhere.
    pub fn bitcode(&self) -> &[u8] {
        let range = self.entry().map(|e| e.bitcode.clone()).unwrap_or_default();
        self.module.bytes.get(range).unwrap_or_default()
    }

    /// The install names of the dynamic libraries the function's library was linked against
    /// ([`Library::dependencies`]).
    pub(crate) fn library_dependencies(&self) -> impl Iterator<Item = &str> {
        self.module.table.dependencies()
    }

    /// Every function of the function's library, in table order ([`Library::functions`]).
    pub(crate) fn library_functions(&self) -> impl Iterator<Item = FunctionInfo<'_>> {
        self.module.table.functions.iter().map(FunctionEntry::info)
    }

    /// The function's index in the library's function table.
    pub fn index(&self) -> u32 {
        self.index
    }

    /// What the library says about the function, without decoding its bitcode.
    pub fn info(&self) -> FunctionInfo<'_> {
        match self.module.table.entry(self.index) {
            Some(e) => e.info(),
            // Unreachable: a `Function` is only made for an index in its library's table.
            None => FunctionInfo {
                name: "",
                stage: FunctionStage::Other(u8::MAX),
                air_hash: [0; 32],
                constants: &[],
            },
        }
    }

    /// The layout of the argument buffer the function takes at buffer index `index`, with the
    /// function constants `constants`: what `newArgumentEncoderWithBufferIndex:` encodes into
    /// (the layout rules are [`ArgumentBufferLayout`]'s). It decodes the function's AIR under
    /// `budget`, and specializes it with `constants` only where a function constant decides the
    /// argument buffer.
    ///
    /// Refused ([`ArgumentLayoutError`]): no argument buffer at the index (a plain buffer, or
    /// nothing), an array of arrays, for which Metal makes no encoder, and the decode's or
    /// specialization's own errors (`Compile`).
    pub fn argument_buffer_layout(
        &self,
        index: u32,
        constants: &FunctionConstantValues,
        budget: &Budget,
    ) -> Result<ArgumentBufferLayout, ArgumentLayoutError> {
        let mut m = Meter::new(budget);
        crate::pipeline::compile::argument_buffer_layout(self, constants, index, &mut m)
    }

    /// The function's reflection, as `-[MTLLibrary reflectionForFunctionWithName:]` answers it
    /// (the rules are [`reflection`](crate::reflection)'s). `None` for a metallib function without
    /// the reflection Metal answers from (no `RFLT` tag), as Metal answers nil. A function of a
    /// bitcode wrapper or raw module answers from its AIR, which Metal cannot load. It decodes the
    /// function's AIR under `budget`.
    ///
    /// Refused: an argument whose answer Metal's has not been measured for, and an index a
    /// function constant computes, for which Metal's library states no value the constant gives
    /// (both `Unsupported` with `Feature::Reflection`), and the decode's own errors.
    pub fn reflection(&self, budget: &Budget) -> Result<Option<FunctionReflection>, Error> {
        let e = self.entry()?;
        if let EntrySource::Metallib(tags) = &e.source {
            if !tags.reflection {
                return Ok(None);
            }
        }
        let mut m = Meter::new(budget);
        crate::reflection::function_reflection(self, &mut m).map(Some)
    }

    /// `returnType` and `arguments` of a `[[stitchable]]` function, as `MTLFunction` answers them:
    /// Core Image asks for them of every kernel it is given. `None` for any other function (Metal
    /// answers nil and no arguments), and for an AIR 2.3 signature that gives only sizes and
    /// alignments. A malformed type fails this query alone. It decodes the AIR under `budget`.
    pub fn stitchable_reflection(
        &self,
        budget: &Budget,
    ) -> Result<Option<StitchableReflection>, Error> {
        crate::reflection::stitchable_reflection(self, &mut Meter::new(budget))
    }

    /// What `MTLFunction` states about the function beyond its name and bindings (the rules are
    /// [`FunctionProperties`]'): its `functionType`, `patchType`, `patchControlPointCount`,
    /// `vertexAttributes` and `stageInputAttributes`. A metallib function answers from its
    /// container tags, as Metal does, decoding nothing; a function of a bitcode wrapper or raw
    /// module answers from its AIR, which Metal cannot load, decoding it under `budget`.
    ///
    /// Refused (`Unsupported` with `Feature::Reflection`): a tag value Metal's answer has not
    /// been measured for, and an attribute index a function constant computes; and the decode's
    /// own errors.
    pub fn properties(&self, budget: &Budget) -> Result<FunctionProperties, Error> {
        let e = self.entry()?;
        match &e.source {
            EntrySource::Metallib(tags) => crate::reflection::metallib_properties(
                e.stage,
                &tags.vertex_attributes,
                &tags.vertex_attribute_types,
                tags.tessellation.as_deref(),
            ),
            EntrySource::Visible { .. } => Ok(crate::reflection::visible_properties()),
            EntrySource::Intersection { .. } => Ok(crate::reflection::intersection_properties()),
            EntrySource::Module { index } => {
                let bitcode = self.bitcode();
                let mut m = Meter::new(budget);
                crate::pipeline::compile::guarded(|| {
                    let decoded = crate::air::decode(bitcode, &mut m)?;
                    let ep = usize::try_from(*index)
                        .ok()
                        .and_then(|i| decoded.abi.entries.get(i))
                        .ok_or_else(|| invariant("a library entry outside its module"))?;
                    crate::reflection::entry_properties(ep)
                })
            }
        }
    }

    /// What `MTLFunction` states about the function made with the constant values `constants`
    /// (`newFunctionWithName:constantValues:error:`), as [`Function::properties`] states about
    /// the function itself, except that an attribute a constant gates off is left out, as Metal
    /// leaves it out: those are answered from the AIR specialized with `constants` (decoded under
    /// `budget`), for a metallib function too. A function made so has no constants left in its
    /// `functionConstantsDictionary`, which Metal answers empty.
    ///
    /// Refused as [`Function::properties`] refuses, and with the specialization's own errors
    /// (a constant value of the wrong type, a required constant without one).
    pub fn specialized_properties(
        &self,
        constants: &FunctionConstantValues,
        budget: &Budget,
    ) -> Result<FunctionProperties, Error> {
        let properties = self.properties(budget)?;
        // Constants decide only stage-input attributes among the properties.
        if properties.stage_input_attributes().is_none() {
            return Ok(properties);
        }
        let mut m = Meter::new(budget);
        crate::pipeline::compile::specialized_properties(self, constants, &mut m)
    }

    /// `functionConstantsDictionary`: the function constants the function reads, by name, each
    /// required unless the function asks whether it is defined (`is_function_constant_defined`),
    /// as measured. A metallib function answers from its `CNST` tag, as Metal does. A bitcode
    /// wrapper's or raw module's AIR lists its constants per module; such a function answers
    /// those its code, its callees, and its entry's metadata read, directly or through the
    /// globals the module's static initializers compute from them, as the metallib linker
    /// writes them into `CNST`, decoded under the standard budget.
    ///
    /// Refused (`Unsupported` with `Feature::Reflection`): a `CNST` type or flag Metal's answer
    /// has not been measured for; a module function whose reads its AIR leaves unknown (a static
    /// initializer that branches on a constant or stores a pointer, a function address its code
    /// takes); and the decode's own errors.
    pub fn function_constants_dictionary(
        &self,
    ) -> Result<BTreeMap<String, ReflectedConstant>, Error> {
        let mut m = Meter::new(&Budget::standard());
        let decode = |bitcode: &[u8], m: &mut Meter| {
            Ok(std::sync::Arc::new(crate::air::decode(bitcode, m)?))
        };
        self.constants_dictionary_with(decode, &mut m)
    }

    /// [`Function::function_constants_dictionary`] under `m`, a module function's AIR decoded by
    /// `decode` (`pipeline::compile`'s stage entries share the decode they keep).
    pub(crate) fn constants_dictionary_with(
        &self,
        decode: impl FnOnce(&[u8], &mut Meter) -> Result<std::sync::Arc<crate::air::Decoded>, Error>,
        m: &mut Meter,
    ) -> Result<BTreeMap<String, ReflectedConstant>, Error> {
        let e = self.entry()?;
        let index = match &e.source {
            EntrySource::Metallib(tags) => {
                return crate::reflection::metallib_constants(&tags.constants);
            }
            _ if e.constants.is_empty() => return Ok(BTreeMap::new()),
            EntrySource::Module { index }
            | EntrySource::Visible { index }
            | EntrySource::Intersection { index } => *index,
        };
        let bitcode = self.bitcode();
        crate::pipeline::compile::guarded(|| {
            let decoded = decode(bitcode, m)?;
            let abi = &decoded.abi;
            let i = usize::try_from(index).ok();
            let func = match &e.source {
                EntrySource::Visible { .. } => {
                    i.and_then(|i| abi.visible_functions.get(i)).map(|v| v.func)
                }
                EntrySource::Intersection { .. } => i
                    .and_then(|i| abi.intersection_functions.get(i))
                    .map(|f| f.func),
                _ => i.and_then(|i| abi.entries.get(i)).map(|ep| ep.func),
            }
            .ok_or_else(|| invariant("a library function outside its module"))?;
            crate::reflection::module_constants(&decoded.module, abi, func, &e.name, m)
        })
    }

    /// The user annotation of a visible or an intersection function, which is no stage, from its
    /// AIR; `None` for any other function. What a dynamic library exports and a Core Image kernel
    /// library's extern function are answered as visible functions without one.
    pub(crate) fn linked_annotation(&self, m: &mut Meter) -> Result<Option<Option<String>>, Error> {
        let e = self.entry()?;
        let visible = match (&e.source, e.stage) {
            (EntrySource::Metallib(_), FunctionStage::Exported | FunctionStage::Extern) => {
                return Ok(Some(None))
            }
            (EntrySource::Metallib(_) | EntrySource::Visible { .. }, FunctionStage::Visible) => {
                true
            }
            (_, FunctionStage::Intersection) => false,
            _ => return Ok(None),
        };
        let decoded = crate::air::decode(self.bitcode(), m)?;
        let abi = &decoded.abi;
        let named = |name: &DiagName| name.to_string() == e.name;
        let annotation = match visible {
            true => (abi.visible_functions.iter())
                .find(|v| named(&v.name))
                .map(|v| &v.user_annotation),
            false => (abi.intersection_functions.iter())
                .find(|f| named(&f.name))
                .map(|f| &f.user_annotation),
        };
        let annotation =
            annotation.ok_or_else(|| invariant("a library function outside its module"))?;
        Ok(Some(annotation.as_ref().map(ToString::to_string)))
    }

    /// `read` of a visible function and its module, from its AIR; `None` for any other function.
    pub(crate) fn with_visible<T>(
        &self,
        m: &mut Meter,
        read: impl FnOnce(
            &crate::air::ir::Module,
            &crate::air::abi::VisibleFunction,
            &mut Meter,
        ) -> Result<T, Error>,
    ) -> Result<Option<T>, Error> {
        let e = self.entry()?;
        if !matches!(
            (&e.source, e.stage),
            (
                EntrySource::Metallib(_) | EntrySource::Visible { .. },
                FunctionStage::Visible
            )
        ) {
            return Ok(None);
        }
        crate::pipeline::compile::guarded(|| {
            let decoded = crate::air::decode(self.bitcode(), m)?;
            let v = (decoded.abi.visible_functions.iter()).find(|v| v.name.to_string() == e.name);
            let v = v.ok_or_else(|| invariant("a library function outside its module"))?;
            read(&decoded.module, v, m).map(Some)
        })
    }

    /// Whether the function is a post-tessellation vertex function, from what the library says
    /// without decoding its bitcode (a metallib function's `TESS` tag, a module entry's
    /// `air.patch`).
    pub(crate) fn post_tessellation(&self) -> bool {
        self.entry().is_ok_and(|e| e.post_tessellation)
    }

    /// The function's row of its library's table.
    fn entry(&self) -> Result<&FunctionEntry, Error> {
        (self.module.table)
            .entry(self.index)
            .ok_or_else(|| invariant("a function index outside its library"))
    }

    /// The function's bitcode and how compile selects and cross-checks its entry.
    pub(crate) fn source(&self) -> Result<FunctionSource<'_>, Error> {
        let e = self.entry()?;
        let bitcode = (self.module.bytes.get(e.bitcode.clone()))
            .ok_or_else(|| invariant("a function's bitcode outside its module"))?;
        Ok(match &e.source {
            // A metallib's visible function is no stage, as a module's is not; nor is a function
            // a dynamic library exports, or a Core Image kernel library's extern function.
            EntrySource::Metallib(_)
                if matches!(
                    e.stage,
                    FunctionStage::Visible | FunctionStage::Exported | FunctionStage::Extern
                ) =>
            {
                FunctionSource::Visible
            }
            EntrySource::Metallib(tags) => FunctionSource::Metallib(Box::new(LibraryFunction {
                name: &e.name,
                stage: e.stage,
                hash: e.air_hash,
                air_version: tags.air_version,
                language_version: tags.language_version,
                bitcode,
                public: container::FunctionPublicMetadata {
                    constants: tags
                        .constants
                        .iter()
                        .map(|(name, data_type, index, flags)| ContainerConstant {
                            name,
                            data_type: *data_type,
                            index: *index,
                            flags: *flags,
                        })
                        .collect(),
                    ..container::FunctionPublicMetadata::default()
                },
                private: Vec::new(),
                raw_tags: Vec::new(),
            })),
            EntrySource::Module { index } => FunctionSource::Module {
                bitcode,
                index: *index,
            },
            EntrySource::Visible { .. } => FunctionSource::Visible,
            // As `AirAbi::check_container` refuses a metallib's.
            EntrySource::Intersection { .. } => {
                return Err(Unsupported::not_implemented(Feature::Stage(6))
                    .naming(DiagName::new(e.name.as_str()))
                    .into())
            }
        })
    }
}

/// A function's bitcode as compile consumes it.
pub(crate) enum FunctionSource<'a> {
    /// A metallib function: its own wrapped module (`bitcode`) and the container tags compile
    /// cross-checks.
    Metallib(Box<LibraryFunction<'a>>),
    /// Entry `index` of a wrapper or raw module.
    Module { bitcode: &'a [u8], index: u32 },
    /// A visible function, a function a dynamic library exports, or a Core Image kernel
    /// library's extern function: not a stage.
    Visible,
}

/// What a library says about one function without decoding its bitcode.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FunctionInfo<'a> {
    pub name: &'a str,
    pub stage: FunctionStage,
    /// SHA-256 of the function's bitcode (its content key): a metallib function's verified
    /// `HASH` (a Core Image kernel library's module's SHA-256, computed, since its `HASH` is not
    /// that), or the hash of the whole wrapper or raw module its entries share.
    pub air_hash: Hash256,
    /// Function constants from the metallib `CNST` tag, or from the module's AIR metadata.
    pub constants: &'a [FunctionConstant],
}

/// A function constant the function declares.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FunctionConstant {
    pub name: String,
    /// The `[[function_constant(index)]]` index, when the constant has one.
    pub index: Option<u32>,
    /// The constant's `MTLDataType`, when the container states a known one. `None` for a wrapper
    /// or raw module, whose AIR metadata spells the type only as an MSL name, and for a `CNST`
    /// value outside the known set.
    pub ty: Option<metal::DataType>,
}

/// Function-constant values supplied with a function (`MTLFunctionConstantValues`), by index or by
/// name. A constant with no value is "not defined": `is_function_constant_defined` folds to false,
/// arguments gated on it are absent, a branch or `select` on it takes its false way, and a value
/// computed from it alone is its type's zero. It compiles for a specialized function (made with
/// constant values, none among them too, or by `newFunctionWithDescriptor:`), whose pipeline plain
/// Metal makes too, its own reads of the constant varying from read to read (docs/API.md,
/// "Accepted differences"). Metal makes no pipeline state of a function made by
/// `newFunctionWithName:` whose function declares a constant: its creation ends the process
/// ([`FunctionDescriptor::needs_specialization`](crate::pipeline::FunctionDescriptor::needs_specialization));
/// the runtime does not ask it and makes the state (docs/API.md, "Accepted differences").
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FunctionConstantValues {
    pub by_index: BTreeMap<u32, FunctionConstantValue>,
    pub by_name: BTreeMap<String, FunctionConstantValue>,
}

impl FunctionConstantValues {
    /// No values: every constant is undefined (Metal semantics, and what PVG guests send).
    pub fn defaults() -> FunctionConstantValues {
        FunctionConstantValues::default()
    }

    /// Whether no value is supplied.
    pub fn is_empty(&self) -> bool {
        self.by_index.is_empty() && self.by_name.is_empty()
    }

    /// Supplies the value of the constant at `index` (`setConstantValue:type:atIndex:`).
    pub fn with_index(mut self, index: u32, value: FunctionConstantValue) -> Self {
        self.by_index.insert(index, value);
        self
    }

    /// Supplies the value of the constant named `name` (`setConstantValue:type:withName:`).
    pub fn with_name(mut self, name: impl Into<String>, value: FunctionConstantValue) -> Self {
        self.by_name.insert(name.into(), value);
        self
    }
}

/// One function-constant value: its Metal data type and its bytes, exactly as Metal's
/// `setConstantValue:type:` takes them: a value of three components may hold the fourth's room
/// too, as its type does in Metal's memory. Whether the bytes fit the type and the declared constant is
/// checked at compile (`DescriptorError::FunctionConstantType`).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FunctionConstantValue {
    pub ty: metal::DataType,
    pub bytes: Box<[u8]>,
}

impl FunctionConstantValue {
    /// A value of type `ty` with these bytes.
    pub fn new(ty: metal::DataType, bytes: impl Into<Box<[u8]>>) -> FunctionConstantValue {
        FunctionConstantValue {
            ty,
            bytes: bytes.into(),
        }
    }
}

#[cfg(test)]
impl Function {
    /// Whether the function's module is still held, by this function or anything else: asked after
    /// the function is dropped, whether something kept it.
    pub(crate) fn module_held(&self) -> impl Fn() -> bool {
        let module = Arc::downgrade(&self.module);
        move || module.strong_count() > 0
    }

    /// Synthetic vertex [`Function`] carrying `name` and `air_hash` without bitcode parsing, for
    /// offline cache unit tests on hosts without `llvm-as`.
    pub(crate) fn synthetic(name: &str, air_hash: Hash256) -> Function {
        let table = Arc::new(Table {
            content_hash: air_hash,
            functions: vec![FunctionEntry {
                name: name.to_owned(),
                stage: FunctionStage::Vertex,
                air_hash,
                constants: Vec::new(),
                module: 0,
                bitcode: 0..0,
                source: EntrySource::Module { index: 0 },
                post_tessellation: false,
            }],
            dynamic: Dynamic::none(),
        });
        let held = Arc::new(Held {
            bytes: Box::new([]),
            table,
            library: Weak::new(),
        });
        Function {
            module: held,
            index: 0,
        }
    }
}
