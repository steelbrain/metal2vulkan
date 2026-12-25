//! Structs in buffers that point to their own type: lists and trees.
//!
//! A buffer's struct may hold a pointer to a struct of its own type, or of one that points back to
//! it, so the type tree a compiled function's metadata states is a graph with cycles. Each case
//! runs one kernel that walks such structs, over nodes the case lays out by their addresses, and
//! one reads each kernel's reflection:
//!
//! | case | the structs |
//! |---|---|
//! | [`LIST`] | a link to the next of its type, in a device buffer |
//! | [`IN_TURN`] | two structs that point to each other |
//! | [`TREE`] | a node that points to an array of nodes |
//! | [`BRANCHES`] | a node with an array of two pointers to nodes |
//! | [`CONSTANTS`] | a link in the constant address space |
//! | [`HOLDER`] | a struct held by value that points back to its holder |
//! | [`ARGUMENTS`] | an argument buffer that points to a list of each address space, beside a texture |
//! | [`WEB`] | a struct that points to both of a pair that point to each other, and to its own type |
//! | [`REFLECTION`] | every kernel's bindings, whose struct types Metal unfolds as deep as they are asked for; the two sides ask [`DEPTH`](crate::function_bindings::DEPTH) levels |
//!
//! Every pointer a kernel follows is either nil, which it tests, or a node's address, and every
//! loop ends by the thread's place.

use crate::case::{call, made, Abort, ArgumentSlot, Case, Handle, Input, MetalSource, Side};
use crate::compute_pass::{ComputePass, ComputeStep, Dispatching, PassResource, USAGE_READ};
use crate::fixture::Fixture;
use crate::function_bindings::bindings_node;
use crate::recording::ShaderRef;
use crate::transcript::{ByteLayout, Element, Node, Observed, Sites, Value};
use metal2vulkan::metal::PixelFormat;

/// The cases' names.
pub const LIST: &str = "self-pointing-list";
pub const IN_TURN: &str = "self-pointing-pair";
pub const TREE: &str = "self-pointing-tree";
pub const BRANCHES: &str = "self-pointing-branches";
pub const CONSTANTS: &str = "self-pointing-constants";
pub const HOLDER: &str = "self-pointing-holder";
pub const ARGUMENTS: &str = "self-pointing-argument-buffer";
pub const WEB: &str = "self-pointing-web";
pub const REFLECTION: &str = "self-pointing-reflection";

/// The fixture.
const FIXTURE: Fixture = Fixture::new("self_pointing_structs");

/// The threads of each dispatch, a word each.
const THREADS: u32 = 4;

/// Eight bytes of a node.
#[derive(Clone, Copy, Debug)]
enum Word {
    /// The address of byte `offset` of an earlier node's buffer.
    To { node: usize, offset: u64 },
    /// No node.
    Nil,
    /// Two words, the lower first.
    Of(u32, u32),
    /// The case's texture.
    Texture,
}

use Word::{Nil, Of, To};

/// The start of node `node`.
const fn to(node: usize) -> Word {
    To { node, offset: 0 }
}

/// A case of the family: a kernel and the buffers of its nodes, the root last.
pub struct SelfPointing {
    name: &'static str,
    entry: &'static str,
    nodes: &'static [&'static [Word]],
}

/// Four links, the head last.
static LINKS: [&[Word]; 4] = [
    &[Nil, Of(44, 0)],
    &[to(0), Of(33, 0)],
    &[to(1), Of(22, 0)],
    &[to(2), Of(11, 0)],
];

/// Three children in one buffer, the second with a child of its own.
static NODES: [&[Word]; 3] = [
    &[Nil, Of(0, 77)],
    &[Nil, Of(0, 21), to(0), Of(1, 22), Nil, Of(0, 23)],
    &[to(1), Of(3, 1)],
];

/// A root of two sides, the left with two of its own and the right with none.
static SIDES: [&[Word]; 5] = [
    &[Nil, Nil, Of(31, 0)],
    &[Nil, Nil, Of(32, 0)],
    &[to(0), to(1), Of(21, 0)],
    &[Nil, Nil, Of(22, 0)],
    &[to(2), to(3), Of(11, 0)],
];

/// Three holders, each struct held pointing to the next.
static HOLDERS: [&[Word]; 3] = [
    &[Nil, Of(5, 0), Of(6, 0)],
    &[to(0), Of(3, 0), Of(4, 0)],
    &[to(1), Of(1, 0), Of(2, 0)],
];

/// The two lists and the argument buffer.
static HELD: [&[Word]; 5] = [
    &[Nil, Of(12, 0)],
    &[to(0), Of(11, 0)],
    &[Nil, Of(14, 0)],
    &[to(2), Of(13, 0)],
    &[to(1), to(3), Word::Texture, Of(3, 0)],
];

/// A pair, a second odd struct before it, and two webs over them.
static WEBS: [&[Word]; 5] = [
    &[Nil, Of(3, 0)],
    &[to(0), Of(4, 0)],
    &[to(1), Of(5, 0)],
    &[to(1), to(2), Nil, Of(6, 0)],
    &[to(1), to(2), to(3), Of(7, 0)],
];

/// The one texel the argument buffer's texture holds.
const TEXEL: u32 = 5;

/// The family's cases that run a kernel.
pub fn all() -> [SelfPointing; 8] {
    let case = |name, entry, nodes| SelfPointing { name, entry, nodes };
    [
        case(LIST, "sps_list", &LINKS),
        case(IN_TURN, "sps_in_turn", &LINKS),
        case(TREE, "sps_tree", &NODES),
        case(BRANCHES, "sps_branch", &SIDES),
        case(CONSTANTS, "sps_constant", &LINKS),
        case(HOLDER, "sps_holder", &HOLDERS),
        case(ARGUMENTS, "sps_arguments", &HELD),
        case(WEB, "sps_web", &WEBS),
    ]
}

impl Case for SelfPointing {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        FIXTURE.shaders(&[self.entry])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = FIXTURE.inputs()?;
        let nodes = format!("{:?} texel {TEXEL} threads {THREADS}", self.nodes);
        inputs.push(Input::bytes("nodes", nodes.as_bytes()));
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = FIXTURE.library(side, sites, "library")?;
        let pipeline = made(
            sites,
            "pipeline",
            side.compute_pipeline(library, self.entry),
        )?;
        let out = made(sites, "out", side.buffer(&[0; 4 * THREADS as usize]))?;
        let mut texture = None;
        if (self.nodes.iter()).any(|node| node.iter().any(|word| matches!(word, Word::Texture))) {
            let bytes = TEXEL.to_le_bytes();
            let answer = side.texture_2d(PixelFormat::R32Uint, [1, 1], 4, &bytes);
            texture = Some(made(sites, "texture", answer)?);
        }
        let mut held: Vec<Handle> = Vec::new();
        for (at, node) in self.nodes.iter().enumerate() {
            let slots: Vec<ArgumentSlot> = (node.iter())
                .map(|word| match *word {
                    To { node, offset } => ArgumentSlot::Address {
                        buffer: held[node],
                        offset,
                    },
                    Nil => ArgumentSlot::Plain(0),
                    Of(low, high) => ArgumentSlot::Plain(u64::from(low) | u64::from(high) << 32),
                    Word::Texture => {
                        ArgumentSlot::Texture(texture.expect("the texture was made above"))
                    }
                })
                .collect();
            held.push(made(
                sites,
                &format!("node/{at}"),
                side.argument_buffer(&slots),
            )?);
        }
        let mut steps = vec![ComputeStep::Pipeline(pipeline)];
        let resources = held.iter().map(|&node| PassResource::Buffer(node));
        for resource in resources.chain(texture.map(PassResource::Texture)) {
            steps.push(ComputeStep::UseResource {
                resource,
                usage: USAGE_READ,
            });
        }
        let root = *held.last().expect("every case has a node");
        for (index, buffer) in (0..).zip([out, root]) {
            steps.push(ComputeStep::Buffer {
                buffer,
                offset: 0,
                index,
            });
        }
        steps.push(ComputeStep::DispatchThreads {
            grid: [THREADS, 1, 1],
            threads: [THREADS, 1, 1],
        });
        let pass = ComputePass {
            dispatching: Dispatching::Serial,
            steps: &steps,
        };
        let outcome = made(sites, "pass", side.compute_pass(&pass))?;
        sites.push(outcome.work("work", &steps));
        if let Some((at, failure)) = outcome.first_refusal() {
            return Err(Abort {
                at: format!("work/step/{at}/{}", steps[at].call()),
                failure: failure.clone(),
            });
        }
        let read = side.read_buffer(out, 0, 4 * THREADS as usize);
        let bytes = call(sites, "read-back", read, |_| Value::Absent)?;
        let layout = ByteLayout::buffer(0, bytes.len() as u64, Element::U32);
        sites.push(Node::leaf("words", Observed::bytes(bytes, layout)));
        Ok(())
    }
}

/// [`REFLECTION`].
pub struct SelfPointingReflection;

/// Every kernel of the fixture, in its order.
const KERNELS: [&str; 9] = [
    "sps_list",
    "sps_in_turn",
    "sps_tree",
    "sps_branch",
    "sps_constant",
    "sps_holder",
    "sps_arguments",
    "sps_web",
    "sps_both",
];

impl Case for SelfPointingReflection {
    fn name(&self) -> &'static str {
        REFLECTION
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        FIXTURE.shaders(&KERNELS)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        FIXTURE.inputs()
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = FIXTURE.library(side, sites, "library")?;
        for kernel in KERNELS {
            sites.push(match side.compute_pipeline_bindings(library, kernel) {
                Ok(bindings) => bindings_node(kernel, &bindings),
                Err(failure) => Node::leaf(kernel, Observed::value(failure.recorded())),
            });
        }
        Ok(())
    }
}
