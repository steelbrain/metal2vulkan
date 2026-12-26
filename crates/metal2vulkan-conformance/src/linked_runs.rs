//! One kernel made with the functions its pipeline links and the values its constants take, and
//! what a dispatch of it wrote.
//!
//! A case states a [`LinkedRun`]: the kernel and how its function was made, the functions the
//! pipeline links in `MTLLinkedFunctions` and how each was made, the visible-function
//! tables made of the state, what lies at buffer index 1, and the threads. The kernel writes
//! 32-bit words to buffer 0.
//!
//! The creation is an answer of its own ([`LinkedOutcome::refused`]): Metal refuses some of these
//! pipelines as the function is made and some as the state is made, and what a program sees of
//! either is that it has no pipeline.

use crate::case::{Answer, Failure, Handle, Side};
use crate::function_facts::ConstantValue;
use crate::texture::{TextureRequest, Upload};
use crate::transcript::{ByteLayout, Element, Node, NodeName, Observed, Value};
use metal2vulkan::metal::PixelFormat;

/// Which library a linked function comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Defining {
    /// The library that holds the kernel.
    Caller,
    /// The library of the functions.
    Functions,
    /// The second library of functions, for a case that has one.
    Another,
}

impl Defining {
    /// The library this names, among a case's.
    pub(crate) fn of<'a, L>(self, caller: &'a L, functions: &'a [L]) -> Answer<&'a L> {
        let named = match self {
            Defining::Caller => Some(caller),
            Defining::Functions => functions.first(),
            Defining::Another => functions.get(1),
        };
        named.ok_or_else(|| Failure::named("NoSuchLibrary", format!("{self:?}")))
    }
}

/// How an `MTLFunction` was made.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MadeBy {
    /// `newFunctionWithName:`, which specializes nothing.
    Name,
    /// `newFunctionWithName:constantValues:error:` with these values, none of them too.
    Constants(Vec<ConstantValue>),
    /// `newFunctionWithDescriptor:error:` under `specializedName`, with these values.
    Specialized(&'static str, Vec<ConstantValue>),
}

impl MadeBy {
    /// The words a case's input fingerprint covers.
    fn words(&self) -> Vec<u8> {
        let (mut out, values) = match self {
            MadeBy::Name => (b"name".to_vec(), &[][..]),
            MadeBy::Constants(values) => (b"constants".to_vec(), &values[..]),
            MadeBy::Specialized(name, values) => {
                (format!("specialized:{name}").into_bytes(), &values[..])
            }
        };
        out.push(b'|');
        out.extend(values.iter().flat_map(ConstantValue::words));
        out
    }
}

/// A function the pipeline links.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Linked {
    /// Its name in its library.
    pub name: &'static str,
    pub defining: Defining,
    pub made: MadeBy,
    /// Whether it is made compiled to a binary (`MTLFunctionOptionCompileToBinary`) and linked in
    /// `binaryFunctions`, not `functions`.
    pub binary: bool,
}

impl Linked {
    /// `name` of the functions' library, made by name.
    pub const fn named(name: &'static str) -> Self {
        Self {
            name,
            defining: Defining::Functions,
            made: MadeBy::Name,
            binary: false,
        }
    }

    /// The same of the second library of functions.
    #[must_use]
    pub fn of_another(mut self) -> Self {
        self.defining = Defining::Another;
        self
    }

    /// The same, compiled to a binary.
    pub fn binary(name: &'static str) -> Self {
        Self {
            binary: true,
            ..Self::named(name)
        }
    }
}

/// What lies at buffer index 1.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Second {
    /// Nothing.
    Unbound,
    /// A second buffer of the kernel's output, read back beside the first.
    Output,
    /// A buffer of these words.
    Words(Vec<u32>),
    /// The table of this number.
    Table(usize),
    /// Nothing; at texture index 0 a one-row `RGBA32Float` texture of these values.
    Texels(Vec<u32>),
    /// An argument buffer holding the resource IDs of two tables from byte `at` on, the null
    /// table's, 0, for `None`. The tables are resident.
    TableIds {
        at: usize,
        tables: [Option<usize>; 2],
    },
}

/// One kernel, how its pipeline is made, and its dispatch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkedRun {
    /// The kernel's name in the caller library.
    pub entry: &'static str,
    /// How its function was made.
    pub made: MadeBy,
    /// `MTLLinkedFunctions`' `functions` and `binaryFunctions`, each list in this order.
    pub linked: Vec<Linked>,
    /// `groups`: each name and the functions of it, by their numbers in `linked`.
    pub groups: Vec<(&'static str, Vec<usize>)>,
    /// The binary functions added to the made state
    /// (`newComputePipelineStateWithAdditionalBinaryFunctions:error:`), a call for each list, each
    /// of the state the last one made. A function that is not [`Linked::binary`] is one made by
    /// name.
    pub added: Vec<Vec<Linked>>,
    /// The tables made of the last state, each its entries: a function's number in `linked` and
    /// then in the lists of `added`, or a null entry.
    pub tables: Vec<Vec<Option<usize>>>,
    /// What lies at buffer index 1.
    pub second: Second,
    /// The threads of the one dispatch, or 0 for a run that makes the pipeline alone.
    pub threads: u32,
    /// The 32-bit words of each output buffer.
    pub words: u32,
    /// `maxCallStackDepth` of the pipeline of a kernel that does not recurse: at least the longest
    /// chain of calls below the kernel, counted in its AIR. `None` leaves Metal's own, one frame.
    pub call_stack: Option<u32>,
    /// What a kernel that recurses takes besides; `None` for the others.
    pub recursion: Option<Recursion>,
}

/// What a kernel that recurses takes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Recursion {
    /// `maxCallStackDepth` of the compute pipeline descriptor, past the deepest chain of calls: a
    /// chain past it has no answer Metal states.
    pub call_stack: u32,
    /// The words of buffer 2, each thread's depth.
    pub depths: Vec<u32>,
}

impl LinkedRun {
    /// Every function the run names, in the order its tables number them.
    pub fn functions(&self) -> impl Iterator<Item = &Linked> {
        self.linked.iter().chain(self.added.iter().flatten())
    }

    /// `entry` made by name, linking nothing, with `threads` threads that write a word each.
    pub const fn new(entry: &'static str, threads: u32) -> Self {
        Self {
            entry,
            made: MadeBy::Name,
            linked: Vec::new(),
            groups: Vec::new(),
            added: Vec::new(),
            tables: Vec::new(),
            second: Second::Unbound,
            threads,
            words: threads,
            call_stack: None,
            recursion: None,
        }
    }

    /// The `maxCallStackDepth` the run states.
    pub fn stated_call_stack(&self) -> Option<u32> {
        let recursion = self.recursion.as_ref().map(|r| r.call_stack);
        recursion.or(self.call_stack)
    }

    /// The words a case's input fingerprint covers: every field.
    pub fn fingerprint(&self) -> Vec<u8> {
        let mut out = self.entry.as_bytes().to_vec();
        out.extend(self.made.words());
        for (at, added) in self.added.iter().enumerate() {
            out.extend(format!("added {at}: {added:?}").into_bytes());
        }
        for linked in &self.linked {
            out.extend(linked.name.as_bytes());
            out.push(matches!(linked.defining, Defining::Caller).into());
            if linked.defining == Defining::Another {
                out.extend(b"another");
            }
            out.extend(linked.made.words());
            if linked.binary {
                out.extend(b"binary");
            }
        }
        out.extend(format!("{:?}{:?}", self.tables, self.second).into_bytes());
        out.extend(self.threads.to_le_bytes());
        out.extend(self.words.to_le_bytes());
        if !self.groups.is_empty() {
            out.extend(format!("groups {:?}", self.groups).into_bytes());
        }
        if let Some(recursion) = &self.recursion {
            out.extend(format!("{recursion:?}").into_bytes());
        }
        if let Some(frames) = self.call_stack {
            out.extend(format!("call stack {frames}").into_bytes());
        }
        out
    }
}

/// `words` as a buffer holds them.
pub fn word_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// The texture of [`Second::Texels`]' `words`, made on `side`.
pub(crate) fn texels(side: &mut dyn Side, words: &[u32]) -> Answer<Handle> {
    let bytes = word_bytes(words);
    let width = words.len() as u32 / 4;
    let upload = [Upload::level_0([width, 1], 16 * width, 1, &bytes)];
    let mut request = TextureRequest::read_2d(PixelFormat::RGBA32Float.as_raw(), width, 1);
    request.uploads = &upload;
    side.texture(&request)
}

/// What a [`LinkedRun`] came to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkedOutcome {
    /// Whether the pipeline's creation was refused, as its function was made, as its state was or
    /// as functions were added to it.
    pub refused: bool,
    /// What the dispatch wrote, where the run has one and the pipeline was made.
    pub ran: Option<Ran>,
}

/// What a dispatch wrote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ran {
    /// The command buffer's status after the wait.
    pub status: Value,
    /// Buffer 0's bytes.
    pub words: Vec<u8>,
    /// Buffer 1's bytes, for [`Second::Output`].
    pub second: Option<Vec<u8>>,
}

impl LinkedOutcome {
    /// The answer of a refused creation.
    pub const REFUSED: Self = Self {
        refused: true,
        ran: None,
    };

    /// The outcome as the sites a case emits under one node, so both sides emit one shape.
    pub fn node(&self, name: impl Into<NodeName>) -> Node {
        let mut node = Node::branch(name, Vec::new()).with(Node::leaf(
            "creation-refused",
            Observed::value(Value::Bool(self.refused)),
        ));
        let Some(ran) = &self.ran else { return node };
        node = node.with(Node::leaf("status", Observed::value(ran.status.clone())));
        let buffers = [("words", Some(&ran.words)), ("second", ran.second.as_ref())];
        for (site, bytes) in buffers {
            if let Some(bytes) = bytes {
                let layout = ByteLayout::buffer(0, bytes.len() as u64, Element::U32);
                node = node.with(Node::leaf(site, Observed::bytes(bytes.clone(), layout)));
            }
        }
        node
    }
}
