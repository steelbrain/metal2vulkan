//! Native visible and intersection function tables.

use super::libraries::{linked_function, MetalLinkedFunctions};
use crate::library_module::{
    ResolvedFunctionEntry, ResolvedIntersectionFunctionEntry,
    ResolvedIntersectionFunctionTableLocation, ResolvedLinkedFunctions,
};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLComputePipelineState, MTLFunctionHandle, MTLIntersectionFunctionSignature,
    MTLIntersectionFunctionTable, MTLIntersectionFunctionTableDescriptor, MTLRenderPipelineState,
    MTLRenderStages, MTLVisibleFunctionTable, MTLVisibleFunctionTableDescriptor,
};

type VisibleFunctionTable = Retained<ProtocolObject<dyn MTLVisibleFunctionTable>>;
type IntersectionFunctionTable = Retained<ProtocolObject<dyn MTLIntersectionFunctionTable>>;

#[derive(Default)]
pub(super) struct MetalFunctionTables {
    pub(super) visible: Vec<(u32, VisibleFunctionTable)>,
    pub(super) intersection: Vec<(
        ResolvedIntersectionFunctionTableLocation,
        IntersectionFunctionTable,
    )>,
}

fn function_table_count(binding: u32, size: u32) -> Result<usize, String> {
    usize::try_from(size).map_err(|_| format!("function table binding {binding} is too large"))
}

fn metal_intersection_signature(
    flags: &[crate::case::IntersectionFunctionSignature],
) -> MTLIntersectionFunctionSignature {
    use crate::case::IntersectionFunctionSignature as Flag;
    flags
        .iter()
        .fold(MTLIntersectionFunctionSignature::None, |bits, flag| {
            bits | match flag {
                Flag::Instancing => MTLIntersectionFunctionSignature::Instancing,
                Flag::TriangleData => MTLIntersectionFunctionSignature::TriangleData,
                Flag::WorldSpaceData => MTLIntersectionFunctionSignature::WorldSpaceData,
                Flag::InstanceMotion => MTLIntersectionFunctionSignature::InstanceMotion,
                Flag::PrimitiveMotion => MTLIntersectionFunctionSignature::PrimitiveMotion,
                Flag::ExtendedLimits => MTLIntersectionFunctionSignature::ExtendedLimits,
                Flag::MaxLevels => MTLIntersectionFunctionSignature::MaxLevels,
                Flag::IntersectionFunctionBuffer => {
                    MTLIntersectionFunctionSignature::IntersectionFunctionBuffer
                }
                Flag::UserData => MTLIntersectionFunctionSignature::UserData,
            }
        })
}

/// The pipeline that makes a case's function tables, a render pipeline for one of its stages.
#[derive(Clone, Copy)]
pub(super) enum TablePipeline<'a> {
    Compute(&'a ProtocolObject<dyn MTLComputePipelineState>),
    Render(
        &'a ProtocolObject<dyn MTLRenderPipelineState>,
        MTLRenderStages,
    ),
}

impl TablePipeline<'_> {
    fn visible_table(
        self,
        descriptor: &MTLVisibleFunctionTableDescriptor,
    ) -> Option<VisibleFunctionTable> {
        match self {
            Self::Compute(pipeline) => pipeline.newVisibleFunctionTableWithDescriptor(descriptor),
            Self::Render(pipeline, stage) => {
                pipeline.newVisibleFunctionTableWithDescriptor_stage(descriptor, stage)
            }
        }
    }

    fn intersection_table(
        self,
        descriptor: &MTLIntersectionFunctionTableDescriptor,
    ) -> Option<IntersectionFunctionTable> {
        match self {
            Self::Compute(pipeline) => {
                pipeline.newIntersectionFunctionTableWithDescriptor(descriptor)
            }
            Self::Render(pipeline, stage) => {
                pipeline.newIntersectionFunctionTableWithDescriptor_stage(descriptor, stage)
            }
        }
    }

    /// The handle of the linked function `entry` names.
    fn handle(
        self,
        linked: &MetalLinkedFunctions,
        entry: &ResolvedFunctionEntry,
    ) -> Result<Retained<ProtocolObject<dyn MTLFunctionHandle>>, String> {
        let function = linked_function(linked, entry)?;
        match self {
            Self::Compute(pipeline) => pipeline.functionHandleWithFunction(function),
            Self::Render(pipeline, stage) => unsafe {
                pipeline.functionHandleWithFunction_stage(function, stage)
            },
        }
        .ok_or_else(|| format!("create handle for linked function {:?}", entry.function))
    }
}

pub(super) fn make_function_tables(
    pipeline: TablePipeline<'_>,
    tables: &ResolvedLinkedFunctions,
    linked: &MetalLinkedFunctions,
) -> Result<MetalFunctionTables, String> {
    let mut result = MetalFunctionTables::default();
    for table in &tables.visible {
        let descriptor = MTLVisibleFunctionTableDescriptor::visibleFunctionTableDescriptor();
        unsafe { descriptor.setFunctionCount(function_table_count(table.binding, table.size)?) };
        let metal_table = pipeline
            .visible_table(&descriptor)
            .ok_or_else(|| format!("create visible function table at binding {}", table.binding))?;
        for entry in &table.entries {
            let handle = pipeline.handle(linked, entry)?;
            unsafe { metal_table.setFunction_atIndex(Some(&handle), entry.index as usize) };
        }
        result.visible.push((table.binding, metal_table));
    }
    for table in &tables.intersection {
        let binding = table.location.buffer_binding();
        let descriptor =
            MTLIntersectionFunctionTableDescriptor::intersectionFunctionTableDescriptor();
        descriptor.setFunctionCount(function_table_count(binding, table.size)?);
        let metal_table = pipeline
            .intersection_table(&descriptor)
            .ok_or_else(|| format!("create intersection function table at binding {binding}"))?;
        for entry in &table.entries {
            match entry {
                ResolvedIntersectionFunctionEntry::Linked(entry) => {
                    let handle = pipeline.handle(linked, entry)?;
                    metal_table.setFunction_atIndex(Some(&handle), entry.index as usize);
                }
                ResolvedIntersectionFunctionEntry::OpaqueTriangle { index, signature } => unsafe {
                    metal_table.setOpaqueTriangleIntersectionFunctionWithSignature_atIndex(
                        metal_intersection_signature(signature),
                        *index as usize,
                    )
                },
            }
        }
        result.intersection.push((table.location, metal_table));
    }
    Ok(result)
}
