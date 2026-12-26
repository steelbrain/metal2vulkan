//! The rt side's pipeline descriptor families: a render, a compute and a tile pipeline descriptor,
//! and a functions descriptor, read back before any state is made.
//!
//! The runtime takes the first two as the translator's ([`rt::RenderPipelineDescriptor`],
//! [`rt::ComputePipelineDescriptor`]), so this side states and reads them through the walk both
//! sides share ([`crate::descriptor_reads`]), each default as the translator holds it. The
//! runtime makes no tile render state, and the tile descriptor is the translator's, which compiles
//! one ([`TileRenderPipelineDescriptor`]). The functions descriptor is the runtime's own
//! ([`rt::RenderPipelineFunctionsDescriptor`]). The runtime keeps no label and takes no binary
//! archive, so those two getters answer refused fields.

use super::RtSide;
use crate::case::{Answer, Failure, Field, Handle};
use crate::compute_descriptors::{ComputeDescriptorFacts, DescriptorSpec as ComputeDescriptorSpec};
use crate::descriptor_reads;
use crate::pipeline_functions::{FunctionsDescriptorFacts, FunctionsDescriptorSpec, Write};
use crate::render_descriptors::{DescriptorSpec, RenderDescriptorFacts};
use crate::tile_descriptors::{DescriptorSpec as TileDescriptorSpec, TileDescriptorFacts};
use metal2vulkan::pipeline::TileRenderPipelineDescriptor;
use metal2vulkan_runtime as rt;

/// `label`: the runtime keeps none, on a descriptor or on what it makes of one.
fn label() -> Field<Option<String>> {
    Err(Failure::unavailable("label"))
}

/// `binaryArchives`: the runtime takes no binary archive.
fn binary_archives() -> Field<u64> {
    Err(Failure::unavailable("binaryArchives"))
}

impl RtSide<'_> {
    /// [`crate::case::Side::render_descriptor_facts`]: the translator's descriptor of the
    /// library's stages, stated and reset as the spec's shape says, then read.
    ///
    /// The runtime has no mutable descriptor object, so Metal's `init` is
    /// `RenderPipelineDescriptor::new` and its `reset` is the same call again, after the stating
    /// ran.
    pub(super) fn render_descriptor(
        &self,
        library: Handle,
        spec: &DescriptorSpec<'_>,
    ) -> Answer<RenderDescriptorFacts> {
        let fresh = || -> Answer<rt::RenderPipelineDescriptor> {
            let mut descriptor =
                rt::RenderPipelineDescriptor::new(self.kernel(library, spec.vertex)?);
            if let Some(fragment) = spec.fragment {
                descriptor.fragment = Some(self.kernel(library, fragment)?);
            }
            Ok(descriptor)
        };
        let mut descriptor = fresh()?;
        if spec.shape.sets() {
            descriptor_reads::state_render(&mut descriptor);
        }
        if spec.shape.resets() {
            descriptor = fresh()?;
        }
        Ok(descriptor_reads::read_render(
            &descriptor,
            label(),
            binary_archives(),
            !spec.shape.resets(),
        ))
    }

    /// [`crate::case::Side::compute_descriptor_facts`], as [`RtSide::render_descriptor`] reads a
    /// render one.
    pub(super) fn compute_descriptor(
        &self,
        library: Handle,
        spec: &ComputeDescriptorSpec<'_>,
    ) -> Answer<ComputeDescriptorFacts> {
        let fresh = || -> Answer<rt::ComputePipelineDescriptor> {
            Ok(rt::ComputePipelineDescriptor::new(
                self.kernel(library, spec.kernel)?,
            ))
        };
        let mut descriptor = fresh()?;
        if spec.shape.sets() {
            descriptor_reads::state_compute(&mut descriptor);
        }
        if spec.shape.resets() {
            descriptor = fresh()?;
        }
        Ok(descriptor_reads::read_compute(
            &descriptor,
            label(),
            binary_archives(),
            !spec.shape.resets(),
        ))
    }

    /// [`crate::case::Side::tile_descriptor_facts`], as [`RtSide::render_descriptor`] reads a
    /// render one.
    pub(super) fn tile_descriptor(
        &self,
        library: Handle,
        spec: &TileDescriptorSpec<'_>,
    ) -> Answer<TileDescriptorFacts> {
        let fresh = || -> Answer<TileRenderPipelineDescriptor> {
            Ok(TileRenderPipelineDescriptor::new(
                self.kernel(library, spec.tile)?,
            ))
        };
        let mut descriptor = fresh()?;
        if spec.shape.sets() {
            descriptor_reads::state_tile(&mut descriptor);
        }
        if spec.assigned {
            descriptor_reads::state_tile_colors(&mut descriptor);
        }
        if spec.shape.resets() {
            descriptor = fresh()?;
        }
        Ok(descriptor_reads::read_tile(
            &descriptor,
            label(),
            binary_archives(),
            !spec.shape.resets(),
        ))
    }

    /// [`crate::case::Side::render_pipeline_functions_descriptor_facts`]: the runtime's descriptor
    /// given each write in order, then its three lists by name. The runtime's list is empty where
    /// Metal's property is nil.
    pub(super) fn functions_descriptor(
        &self,
        library: Handle,
        spec: &FunctionsDescriptorSpec<'_>,
    ) -> Answer<FunctionsDescriptorFacts> {
        let library = self.held_library(library)?;
        let written = |list: &mut Vec<rt::LinkedFunction>, writes: &[Write<'_>]| -> Answer<()> {
            for write in writes {
                *list = match write {
                    Write::Functions(names) => (names.iter())
                        .map(|name| {
                            let function = (library.function(name))
                                .map_err(|error| self.on.translation_failure(&error))?;
                            Ok(rt::LinkedFunction::new(function))
                        })
                        .collect::<Answer<_>>()?,
                    Write::Nil => Vec::new(),
                };
            }
            Ok(())
        };
        let mut descriptor = rt::RenderPipelineFunctionsDescriptor::new();
        written(
            &mut descriptor.vertex_additional_binary_functions,
            spec.vertex,
        )?;
        written(
            &mut descriptor.fragment_additional_binary_functions,
            spec.fragment,
        )?;
        written(&mut descriptor.tile_additional_binary_functions, spec.tile)?;
        let names = |list: &[rt::LinkedFunction]| {
            (list.iter())
                .map(|held| held.function.info().name.to_owned())
                .collect()
        };
        Ok(FunctionsDescriptorFacts {
            vertex: names(&descriptor.vertex_additional_binary_functions),
            fragment: names(&descriptor.fragment_additional_binary_functions),
            tile: names(&descriptor.tile_additional_binary_functions),
        })
    }
}
