//! The programs whose reflection a case asks for, whole: the functions of a library as the
//! library itself reflects them, and a pipeline as its descriptor states it, function constants,
//! vertex or stage input descriptor and tessellation included.
//!
//! [`crate::function_bindings`] holds what an answer is made of. The two sides make each program
//! here from the same value and answer in those types.

use crate::case::{StageInput, TilePipelineSpec};
use crate::function_bindings::{bindings_node, BindingFacts, StageBindings};
use crate::function_facts::ConstantValue;
use crate::render::{TessellationState, VertexLayout};
use crate::transcript::{Node, NodeName, Observed, Value};
use metal2vulkan::metal::{PixelFormat, PrimitiveTopologyClass};

/// The format of the one color attachment a drawing program's pipeline has.
pub const ATTACHMENT: PixelFormat = PixelFormat::RGBA8Unorm;

/// A pipeline a case asks the reflection of, by its functions' names in the library.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReflectedProgram {
    /// `MTLComputePipelineDescriptor`: the kernel, made with `constants`, and its
    /// `stageInputDescriptor`.
    Kernel {
        entry: &'static str,
        constants: Vec<ConstantValue>,
        stage_input: Option<StageInput>,
    },
    /// `MTLRenderPipelineDescriptor`: the vertex function, made with `constants`, the fragment
    /// function, if any, made with none, the vertex descriptor and, for a post-tessellation
    /// vertex function, the tessellation state.
    Drawing {
        vertex: &'static str,
        fragment: Option<&'static str>,
        constants: Vec<ConstantValue>,
        inputs: Option<VertexLayout<'static>>,
        tessellation: Option<TessellationState>,
    },
    /// [`Self::Drawing`] with the fragment function made with the constants too, and the
    /// pipeline's `inputPrimitiveTopology`, which Metal wants of a vertex function that writes a
    /// layer.
    Specialized {
        vertex: &'static str,
        fragment: &'static str,
        constants: Vec<ConstantValue>,
        inputs: Option<VertexLayout<'static>>,
        tessellation: Option<TessellationState>,
        topology: PrimitiveTopologyClass,
    },
    /// The pipeline of a vertex and a fragment function whose one color attachment is of `format`,
    /// for an output [`ATTACHMENT`] does not take.
    Into {
        vertex: &'static str,
        fragment: &'static str,
        format: PixelFormat,
    },
    /// `MTLTileRenderPipelineDescriptor`.
    Tile(TilePipelineSpec<'static>),
}

impl ReflectedProgram {
    /// The kernel `entry` alone.
    pub fn kernel(entry: &'static str) -> Self {
        Self::specialized(entry, Vec::new())
    }

    /// The kernel `entry` made with `constants`.
    pub fn specialized(entry: &'static str, constants: Vec<ConstantValue>) -> Self {
        Self::Kernel {
            entry,
            constants,
            stage_input: None,
        }
    }

    /// The drawing pipeline of `vertex` and `fragment`, fetching by `inputs`.
    pub fn drawing(
        [vertex, fragment]: [&'static str; 2],
        inputs: Option<VertexLayout<'static>>,
    ) -> Self {
        Self::Drawing {
            vertex,
            fragment: Some(fragment),
            constants: Vec::new(),
            inputs,
            tessellation: None,
        }
    }

    /// The program whose kernel or vertex function is made with `values`; a tile function and one
    /// that draws [`Self::Into`] a format take none.
    #[must_use]
    pub fn with(mut self, values: Vec<ConstantValue>) -> Self {
        match &mut self {
            Self::Kernel { constants, .. }
            | Self::Drawing { constants, .. }
            | Self::Specialized { constants, .. } => *constants = values,
            Self::Into { .. } | Self::Tile(_) => {}
        }
        self
    }
}

/// What a pipeline's reflection answered: `MTLComputePipelineReflection.bindings`, or the five
/// stage lists of `MTLRenderPipelineReflection`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProgramReflection {
    Kernel(Vec<BindingFacts>),
    Stages(StageBindings),
}

impl ProgramReflection {
    /// The answer as the sites a case emits under one node, so both sides emit one shape.
    pub fn node(&self, name: impl Into<NodeName>) -> Node {
        match self {
            Self::Kernel(bindings) => bindings_node(name, bindings),
            Self::Stages(stages) => stages.node(name),
        }
    }
}

/// What a library's own reflection of one function answers: `MTLFunctionReflection`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LibraryReflection {
    /// `userAnnotation`.
    pub user_annotation: Option<String>,
    /// `bindings`.
    pub bindings: Vec<BindingFacts>,
}

impl LibraryReflection {
    /// The answer as the sites a case emits under one node, so both sides emit one shape. `None`
    /// is Metal's nil, for a function a library reflects nothing of.
    pub fn node(held: &Option<Self>, name: impl Into<NodeName>) -> Node {
        let Some(held) = held else {
            return Node::leaf(name, Observed::value(Value::unit_variant("None")));
        };
        let annotation = match &held.user_annotation {
            Some(text) => Value::Variant {
                name: "Some".to_owned(),
                payload: Box::new(Value::Lines(vec![text.clone()])),
            },
            None => Value::unit_variant("None"),
        };
        Node::branch(name, Vec::new())
            .with(Node::leaf("user_annotation", Observed::value(annotation)))
            .with(bindings_node("bindings", &held.bindings))
    }
}
