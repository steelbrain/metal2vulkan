//! Metal's side of [`crate::case::Side::stitched_library`]: the graphs a case states, as
//! `MTLFunctionStitchingGraph`s, and the library the device stitches of them.

use super::{keep, MetalSide};
use crate::case::{Answer, Failure, Handle};
use metal2vulkan_devtools::stitched::{Graph, Operand};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::AnyThread;
use objc2_foundation::{NSArray, NSString};
use objc2_metal::{
    MTLDevice, MTLFunction, MTLFunctionStitchingAttribute, MTLFunctionStitchingFunctionNode,
    MTLFunctionStitchingGraph, MTLFunctionStitchingInputNode, MTLFunctionStitchingNode, MTLLibrary,
    MTLStitchedLibraryDescriptor,
};

/// One graph: a node a call, in order, and the last its output.
fn graph(stated: &Graph<'_>) -> Answer<Retained<MTLFunctionStitchingGraph>> {
    let none = || Failure::named("NoNode", stated.name);
    let mut nodes: Vec<Retained<MTLFunctionStitchingFunctionNode>> = Vec::new();
    for node in stated.nodes {
        let mut arguments: Vec<Retained<ProtocolObject<dyn MTLFunctionStitchingNode>>> = Vec::new();
        for argument in node.args {
            arguments.push(match argument {
                Operand::Input(index) => {
                    // SAFETY: the index is one of the graph's own inputs.
                    let input: Retained<MTLFunctionStitchingInputNode> = unsafe {
                        MTLFunctionStitchingInputNode::initWithArgumentIndex(
                            MTLFunctionStitchingInputNode::alloc(),
                            index as usize,
                        )
                    };
                    ProtocolObject::from_retained(input)
                }
                Operand::Node(earlier) => {
                    let earlier = nodes.get(earlier).ok_or_else(none)?;
                    ProtocolObject::from_retained(earlier.clone())
                }
            });
        }
        nodes.push(
            MTLFunctionStitchingFunctionNode::initWithName_arguments_controlDependencies(
                MTLFunctionStitchingFunctionNode::alloc(),
                &NSString::from_str(node.function),
                &NSArray::from_retained_slice(&arguments),
                &NSArray::new(),
            ),
        );
    }
    let output = nodes.pop().ok_or_else(none)?;
    let attributes: Retained<NSArray<ProtocolObject<dyn MTLFunctionStitchingAttribute>>> =
        NSArray::new();
    Ok(
        MTLFunctionStitchingGraph::initWithFunctionName_nodes_outputNode_attributes(
            MTLFunctionStitchingGraph::alloc(),
            &NSString::from_str(stated.name),
            &NSArray::from_retained_slice(&nodes),
            Some(&output),
            &attributes,
        ),
    )
}

impl MetalSide {
    /// [`crate::case::Side::stitched_library`].
    pub(super) fn stitched(&mut self, library: Handle, graphs: &[Graph<'_>]) -> Answer<Handle> {
        let source: Retained<ProtocolObject<dyn MTLLibrary>> = self.held_library(library)?;
        let mut names: Vec<&str> = Vec::new();
        for node in graphs.iter().flat_map(|graph| graph.nodes) {
            if !names.contains(&node.function) {
                names.push(node.function);
            }
        }
        let mut functions: Vec<Retained<ProtocolObject<dyn MTLFunction>>> = Vec::new();
        for name in names {
            functions.push(
                source
                    .newFunctionWithName(&NSString::from_str(name))
                    .ok_or_else(|| Failure::named("NoSuchFunction", name.to_owned()))?,
            );
        }
        let graphs = graphs.iter().map(graph).collect::<Answer<Vec<_>>>()?;
        let descriptor: Retained<MTLStitchedLibraryDescriptor> =
            MTLStitchedLibraryDescriptor::new();
        descriptor.setFunctionGraphs(&NSArray::from_retained_slice(&graphs));
        // SAFETY: every function is stitchable and of this device's library.
        unsafe { descriptor.setFunctions(&NSArray::from_retained_slice(&functions)) };
        let stitched: Retained<ProtocolObject<dyn MTLLibrary>> = self
            .device
            .newLibraryWithStitchedDescriptor_error(&descriptor)
            .map_err(|error| {
                Failure::named(
                    "NewLibraryWithStitchedDescriptor",
                    error.localizedDescription().to_string(),
                )
            })?;
        Ok(keep(&mut self.libraries, stitched))
    }
}
