//! The suite's case set.
//!
//! Where Metal's whole path is public, record mode **runs** the case on Metal: the mesh draws, the
//! mesh draws behind a barrier, and the mesh draws of an indirect command buffer's own-state
//! commands among them. Where it is not, the case carries our own measurement and forbids
//! re-recording: the texture fills, whose `fillTexture:` is Apple SPI, and an indirect command's
//! read-back through private getters. The reason is always the *call*, never the pixel format a
//! case names.
//!
//! [`rate_maps`] is the family where Metal's own API validation layer and plain Metal disagree,
//! and it is what exercises the recording's second oracle ([`crate::validated`]).
//!
//! [`texture_accesses`] records each texture slot's access as Metal's render-pipeline reflection
//! states it, and [`textures`] what every uncompressed colour format's texture answers: what a
//! fresh level 0 reads, what a host round trip gives back, and whether the bytes between the rows
//! stayed as they were.
//!
//! No case here can fault a GPU, hang it, trip its watchdog or end Metal's process.
//!
//! # A coverage gap, named here because no case can see it
//!
//! **A pipeline's declared depth and stencil formats are not tested by anything.** Metal requires
//! `MTLRenderPipelineDescriptor` to declare them before a pipeline may test or write either, while
//! our runtime derives the attachment from the render pass descriptor at encode time and does not
//! need the declaration. The two sides therefore disagreed on those two fields for as long as they
//! existed -- the Metal side set them, our side set neither -- and **no case's verdict moved when
//! that was fixed**: `visibility`'s depth rows and `shader_stencil`'s stencil rows answer the same
//! with the formats forwarded and without, and [`srgb_fetch`]'s depth row answers exactly what its
//! three-draw row answers.
//!
//! So those families cover less than their names suggest: none of them distinguishes a pipeline
//! with depth from one without. The case that would is a **refusal** case -- state a format that
//! disagrees with the pass's attachment, or omit it where the pass has one, and compare our typed
//! error against Metal's, with Metal's own API validation beside it where it also refuses. Nobody
//! has written it. Until somebody does, those two fields are held by construction alone, by
//! `tests::the_runtime_side_forwards_every_field_of_a_pipeline_spec`.

pub mod alpha_coverage_pairs;
pub mod alpha_to_one_formats;
pub mod argument_encoder_crossings;
pub mod argument_encoders;
pub mod astc_textures;
pub mod attached_depth_reads;
pub mod attribute_formats;
pub mod attribute_strides;
pub mod bicubic_texel_classes;
pub mod binary_archives;
pub mod blend_interactions;
pub mod blend_sweeps;
pub mod blit_draw_commands;
pub mod blit_encoder_commands;
pub mod blit_indirect_commands;
pub mod block_writes_only;
pub mod border_swizzles;
pub mod buffer_bind_off_alignment;
pub mod buffer_blits;
pub mod buffer_depth_samples;
pub mod buffer_sibling_reads;
pub mod buffer_tails;
pub mod buffer_target_clears;
pub mod buffer_texture_blits;
pub mod buffer_textures;
pub mod chroma_pairs;
pub mod color_write_masks;
pub mod command_buffer_errors;
pub mod command_buffer_facts;
pub mod command_queues;
pub mod compressed_blits;
pub mod compressed_decode;
pub mod compressed_moves;
pub mod compressed_render_targets;
pub mod compressed_small_levels;
pub mod compressed_views;
pub mod compute_encoder_commands;
pub mod compute_heap_residency;
pub mod compute_pipeline_descriptors;
pub mod compute_render_chains;
pub mod compute_threadgroups;
pub mod copy_out_strides;
pub mod denormal_word_fetches;
pub mod depth_clear_codes;
pub mod depth_colour_reads;
pub mod depth_past_range;
pub mod depth_qualifiers;
pub mod depth_resolve_pairs;
pub mod depth_stencil_copies;
pub mod depth_stencil_space;
pub mod depth_texel_reads;
pub mod device_queries;
pub mod discard_hoist;
pub mod draw_state_changes;
pub mod dynamic_libraries;
pub mod edge_functions;
pub mod empty_command_buffers;
pub mod etc_textures;
pub mod event_orders;
pub mod extended_range_blends;
pub mod extended_range_fetch;
pub mod extended_range_gamut;
pub mod extended_range_gradients;
pub mod extended_range_multiply;
pub mod extended_range_plane_pair;
pub mod extended_range_planes;
pub mod extended_range_targets;
pub mod extended_range_two_planes;
pub mod extended_swizzles;
pub mod fence_orders;
pub mod fetch_commands;
pub mod fetch_ordered;
pub mod format_copies;
pub mod format_footprints;
pub mod fragment_imageblock_reflection;
pub mod frame_chains;
pub mod fresh_contents;
pub mod function_bindings;
pub mod function_constant_setters;
pub mod function_constants_half3;
pub mod function_facts;
pub mod half_derivatives;
pub mod half_output_blends;
pub mod half_read_nans;
pub mod half_storage_writes;
pub mod half_texel_nans;
pub mod half_write_nans;
pub mod handler_waits;
pub mod heap_facts;
pub mod heap_metal_sizes;
pub mod heap_plane_targets;
pub mod host_detach;
pub mod host_page_writes;
pub mod host_writes;
pub mod imageblock_sizes;
pub mod imageblock_slice_past_grid;
pub mod indirect_command_depth;
pub mod indirect_commands;
pub mod indirect_private_types;
pub mod indirect_ranges;
pub mod int_attributes;
pub mod integer_color_outputs;
pub mod integer_storage_writes;
pub mod layered_attachment_reads;
pub mod layered_targets;
pub mod level_sizes;
pub mod library_facts;
pub mod line_multisample_coverage;
pub mod managed_naming;
pub mod math_routines;
pub mod mesh_barriers;
pub mod mesh_clip_distances;
pub mod mesh_commands;
pub mod mesh_depth_bias;
pub mod mesh_draws;
pub mod mesh_ids_and_indices;
pub mod mesh_lines;
pub mod mesh_narrower_inputs;
pub mod mesh_partial_barriers;
pub mod mesh_pipeline_descriptors;
pub mod mesh_pipeline_reflection;
pub mod mesh_point_sizes;
pub mod mesh_resources;
pub mod nan_integer_conversions;
pub mod nearest_positions;
pub mod norm_storage_writes;
pub mod one_level_filters;
pub mod padded_blends;
pub mod padded_plane_handles;
pub mod pass_attachment_pairs;
pub mod pass_bound_pairs;
pub mod pass_bytes;
pub mod pass_sequence_actions;
pub mod pass_start_reads;
pub mod pass_unattached_between;
pub mod pass_unattached_colors;
pub mod pipeline_descriptors;
pub mod pipeline_facts;
pub mod pipeline_functions;
pub mod pipeline_handlers;
pub mod pipeline_limits;
pub mod pipeline_option_reflection;
pub mod pipeline_options;
pub mod pixel_downscales;
pub mod pixel_samplers;
pub mod primitive_places;
pub mod primitive_type_crossings;
pub mod pvrtc_cpu_order;
pub mod pvrtc_rows;
pub mod quad_helpers;
pub mod rate_map_degenerate_forms;
pub mod rate_map_sweeps;
pub mod rate_maps;
pub mod read_through;
pub mod read_write_tiers;
pub mod reconvergence;
pub mod render_chains;
pub mod render_depth_stencil_state;
pub mod render_draw_forms;
pub mod render_pass_descriptors;
pub mod render_residency;
pub mod render_state;
pub mod resolve_one_aspect;
pub mod resolve_read_only;
pub mod resolve_then_load;
pub mod resource_facts;
pub mod rgb10a2_srgb;
pub mod rotated_planes;
pub mod rotated_targets;
pub mod sample_fills;
pub mod sample_interpolants;
pub mod sample_position_reads;
pub mod sample_positions;
pub mod sampler_bind_clamps;
pub mod sampler_crossings;
pub mod sampler_filtering;
pub mod scheduled_handlers;
pub mod shader_stencil;
pub mod shared_creator_formats;
pub mod shared_events;
pub mod shared_exponent_draws;
pub mod shared_exponent_storage;
pub mod signed_remainders;
pub mod simdgroup_lockstep;
pub mod slot_argument_samplers;
pub mod snorm_tile_store;
pub mod sparse_heaps;
pub mod sparse_mappings;
pub mod sparse_read_through;
pub mod sparse_status;
pub mod sparse_tiles;
pub mod srgb_fetch;
pub mod srgb_storage_fragment_writes;
pub mod srgb_storage_writes;
pub mod stage_in_regions;
pub mod stage_in_unread;
pub mod stencil_beside_depth_samples;
pub mod stencil_resolve_pairs;
pub mod stencil_resolved_sample;
pub mod storage_alias_writes;
pub mod surface_fills;
pub mod surface_textures;
pub mod swizzled_storage;
pub mod tessellation_crossings;
pub mod tessellation_rendered;
pub mod tessellation_sweeps;
pub mod texel_swizzles;
pub mod texel_views;
pub mod texture_accesses;
pub mod texture_buffer_fills;
pub mod texture_buffer_tails;
pub mod texture_descriptor_pairs;
pub mod texture_fills;
pub mod texture_view_casts;
pub mod texture_views;
pub mod textures;
pub mod threadgroup_start;
pub mod tile_pipeline_descriptors;
pub mod tile_pipeline_reflection;
pub mod tile_threadgroups;
pub mod tiled_textures;
pub mod topology_classes;
pub mod two_plane_copies;
pub mod two_plane_heap_blits;
pub mod two_plane_samples;
pub mod two_plane_usages;
pub mod unmatched_varyings;
pub mod usage_flags;
pub mod ushort_grid;
pub mod vector_word_phases;
pub mod vertex_attachment_reads;
pub mod vertex_attribute_strides;
pub mod vertex_constant_step;
pub mod vertex_fetch_reach;
pub mod vertex_formats;
pub mod vertex_offset_misaligned;
pub mod vertex_step_rate;
pub mod vertex_stride_binds;
pub mod viewport_cuts;
pub mod viewport_maps;
pub mod visibility;
pub mod visibility_fetches;
pub mod visible_tables;
pub mod wide_int_attributes;
pub mod wide_points;
pub mod write_after_read;
pub mod xr10_surface_planes;
pub mod ycbcr_converted_targets;
pub mod ycbcr_gathers;
pub mod ycbcr_minify;
pub mod ycbcr_plane_samples;
pub mod ycbcr_plane_targets;
pub mod ycbcr_ten_bit_codes;
pub mod ycbcr_textures;

use crate::case::Case;

/// Every case of the suite, in the order the report lists them.
pub fn all() -> Vec<Box<dyn Case>> {
    let mut cases: Vec<Box<dyn Case>> = Vec::new();
    for case in pass_bytes::all() {
        cases.push(Box::new(case));
    }
    cases.push(Box::new(indirect_private_types::private_type_getters()));
    cases.extend(indirect_command_depth::boxed());
    cases.extend(indirect_commands::boxed());
    cases.extend(indirect_ranges::boxed());
    for case in math_routines::all() {
        cases.push(Box::new(case));
    }
    cases.push(Box::new(signed_remainders::case()));
    cases.push(Box::new(ushort_grid::case()));
    cases.push(Box::new(half_derivatives::case()));
    cases.push(Box::new(stage_in_regions::stage_in_region_clamps()));
    for case in compressed_decode::all() {
        cases.push(Box::new(case));
    }
    for case in etc_textures::all() {
        cases.push(Box::new(case));
    }
    for case in astc_textures::all() {
        cases.push(Box::new(case));
    }
    cases.extend(compressed_render_targets::all());
    for case in argument_encoders::all() {
        cases.push(Box::new(case));
    }
    for case in argument_encoder_crossings::all() {
        cases.push(Box::new(case));
    }
    for case in function_bindings::all() {
        cases.push(Box::new(case));
    }
    for case in function_facts::all() {
        cases.push(Box::new(case));
    }
    for case in library_facts::all() {
        cases.push(Box::new(case));
    }
    for case in pipeline_facts::all() {
        cases.push(Box::new(case));
    }
    for case in pipeline_options::all() {
        cases.push(Box::new(case));
    }
    for case in visible_tables::all() {
        cases.push(Box::new(case));
    }
    for case in pipeline_functions::all() {
        cases.push(Box::new(case));
    }
    for case in pipeline_descriptors::all() {
        cases.push(Box::new(case));
    }
    for case in pipeline_handlers::all() {
        cases.push(Box::new(case));
    }
    for case in pipeline_option_reflection::all() {
        cases.push(Box::new(case));
    }
    for case in binary_archives::all() {
        cases.push(Box::new(case));
    }
    for case in dynamic_libraries::all() {
        cases.push(Box::new(case));
    }
    for case in compute_pipeline_descriptors::all() {
        cases.push(Box::new(case));
    }
    for case in tile_pipeline_descriptors::all() {
        cases.push(Box::new(case));
    }
    for case in mesh_pipeline_descriptors::all() {
        cases.push(Box::new(case));
    }
    for case in tile_pipeline_reflection::all() {
        cases.push(Box::new(case));
    }
    for case in fragment_imageblock_reflection::all() {
        cases.push(Box::new(case));
    }
    for case in mesh_pipeline_reflection::all() {
        cases.push(Box::new(case));
    }
    for case in render_pass_descriptors::all() {
        cases.push(Box::new(case));
    }
    for case in compressed_blits::all() {
        cases.push(Box::new(case));
    }
    for case in compressed_moves::all() {
        cases.push(Box::new(case));
    }
    for case in compressed_small_levels::all() {
        cases.push(Box::new(case));
    }
    for case in compressed_views::all() {
        cases.push(Box::new(case));
    }
    for case in pvrtc_rows::all() {
        cases.push(Box::new(case));
    }
    for case in pvrtc_cpu_order::all() {
        cases.push(Box::new(case));
    }
    for case in level_sizes::all() {
        cases.push(Box::new(case));
    }
    for case in border_swizzles::all() {
        cases.push(Box::new(case));
    }
    for case in format_copies::all() {
        cases.push(Box::new(case));
    }
    cases.push(Box::new(depth_stencil_copies::DepthStencilCopies));
    cases.push(Box::new(copy_out_strides::CopyOutStrides));
    for case in nearest_positions::all() {
        cases.push(Box::new(case));
    }
    for case in wide_points::all() {
        cases.push(Box::new(case));
    }
    for case in primitive_places::all() {
        cases.push(Box::new(case));
    }
    cases.push(Box::new(depth_clear_codes::DepthClearCodes));
    for case in depth_past_range::all() {
        cases.push(Box::new(case));
    }
    cases.push(Box::new(sample_interpolants::SampleInterpolants));
    for case in depth_qualifiers::all() {
        cases.push(Box::new(case));
    }
    for case in discard_hoist::all() {
        cases.push(Box::new(case));
    }
    for case in reconvergence::all() {
        cases.push(Box::new(case));
    }
    for case in quad_helpers::all() {
        cases.push(Box::new(case));
    }
    for case in int_attributes::all() {
        cases.push(Box::new(case));
    }
    for case in wide_int_attributes::all() {
        cases.push(Box::new(case));
    }
    for case in unmatched_varyings::all() {
        cases.push(Box::new(case));
    }
    for case in layered_attachment_reads::all() {
        cases.push(Box::new(case));
    }
    for case in vertex_formats::all() {
        cases.push(Box::new(case));
    }
    cases.extend(tessellation_sweeps::boxed());
    cases.extend(tessellation_crossings::boxed());
    for case in tessellation_rendered::all() {
        cases.push(Box::new(case));
    }
    for case in attribute_formats::all() {
        cases.push(Box::new(case));
    }
    cases.push(Box::new(attribute_formats::ClassCrossings));
    for case in extended_range_planes::all() {
        cases.push(Box::new(case));
    }
    for case in depth_texel_reads::all() {
        cases.push(Box::new(case));
    }
    for case in depth_colour_reads::all() {
        cases.push(Box::new(case));
    }
    for case in extended_range_two_planes::all() {
        cases.push(Box::new(case));
    }
    for case in two_plane_samples::all() {
        cases.push(Box::new(case));
    }
    for case in rgb10a2_srgb::all() {
        cases.push(Box::new(case));
    }
    for case in pixel_samplers::all() {
        cases.push(Box::new(case));
    }
    for case in pixel_samplers::subnormals() {
        cases.push(Box::new(case));
    }
    for case in pixel_downscales::all() {
        cases.push(Box::new(case));
    }
    for case in half_write_nans::all() {
        cases.push(Box::new(case));
    }
    for case in half_read_nans::all() {
        cases.push(Box::new(case));
    }
    for case in read_through::all() {
        cases.push(Box::new(case));
    }
    for case in half_texel_nans::all() {
        cases.push(Box::new(case));
    }
    cases.push(Box::new(denormal_word_fetches::all().remove(0)));
    for case in half_storage_writes::all() {
        cases.push(Box::new(case));
    }
    for case in integer_storage_writes::all() {
        cases.push(Box::new(case));
    }
    for case in integer_color_outputs::all() {
        cases.push(Box::new(case));
    }
    for case in half_output_blends::all() {
        cases.push(Box::new(case));
    }
    cases.extend(extended_range_targets::all());
    for case in extended_range_blends::all() {
        cases.push(Box::new(case));
    }
    for case in extended_range_blends::raw_masked() {
        cases.push(Box::new(case));
    }
    for case in extended_range_multiply::all() {
        cases.push(Box::new(case));
    }
    for case in extended_range_plane_pair::all() {
        cases.push(Box::new(case));
    }
    for case in extended_range_gamut::draws() {
        cases.push(Box::new(case));
    }
    for case in extended_range_gamut::unwritten() {
        cases.push(Box::new(case));
    }
    for case in extended_range_gamut::masked() {
        cases.push(Box::new(case));
    }
    for case in alpha_to_one_formats::all() {
        cases.push(Box::new(case));
    }
    for case in extended_range_gradients::draws() {
        cases.push(Box::new(case));
    }
    for case in padded_blends::all() {
        cases.push(Box::new(case));
    }
    for case in extended_range_fetch::all() {
        cases.push(Box::new(case));
    }
    cases.push(Box::new(texture_buffer_fills::streams()));
    cases.push(Box::new(texture_buffer_fills::groups()));
    cases.push(Box::new(texture_buffer_fills::long_fills()));
    cases.push(Box::new(two_plane_heap_blits::heap_blits()));
    cases.push(Box::new(heap_plane_targets::HeapPlaneTargets));
    cases.push(Box::new(two_plane_copies::row_blits()));
    cases.push(Box::new(two_plane_copies::announced_row_blits()));
    cases.push(Box::new(two_plane_copies::pad_fills()));
    for case in texture_fills::all() {
        cases.push(Box::new(case));
    }
    for case in texture_fills::heap_fill_runs() {
        cases.push(Box::new(case));
    }
    for case in sample_fills::all() {
        cases.push(Box::new(case));
    }
    for case in mesh_draws::all() {
        cases.push(Box::new(case));
    }
    cases.push(Box::new(mesh_lines::MeshLines));
    cases.push(Box::new(mesh_depth_bias::MeshDepthBias));
    cases.push(Box::new(mesh_point_sizes::MeshPointSizes));
    cases.push(Box::new(mesh_resources::MeshResources));
    cases.push(Box::new(mesh_clip_distances::MeshClipDistances));
    cases.push(Box::new(mesh_ids_and_indices::MeshIdsAndIndices));
    cases.push(Box::new(mesh_narrower_inputs::MeshNarrowerInputs));
    for case in mesh_barriers::all() {
        cases.push(Box::new(case));
    }
    for case in mesh_partial_barriers::all() {
        cases.push(Box::new(case));
    }
    for case in pipeline_limits::all() {
        cases.push(Box::new(case));
    }
    cases.push(Box::new(mesh_commands::own_state_commands()));
    cases.push(Box::new(mesh_commands::unordered_draws()));
    cases.push(Box::new(surface_fills::over_planes_and_buffers()));
    cases.extend(surface_textures::all());
    cases.extend(texture_view_casts::all());
    for case in rate_maps::all() {
        cases.push(Box::new(case));
    }
    for case in rate_map_sweeps::all() {
        cases.push(Box::new(case));
    }
    for case in rate_map_sweeps::parameter_data() {
        cases.push(Box::new(case));
    }
    for case in rate_map_degenerate_forms::all() {
        cases.push(Box::new(case));
    }
    for case in tile_threadgroups::all() {
        cases.push(Box::new(case));
    }
    for case in format_footprints::all() {
        cases.push(Box::new(case));
    }
    for case in heap_metal_sizes::all() {
        cases.push(Box::new(case));
    }
    for case in heap_facts::all() {
        cases.push(Box::new(case));
    }
    cases.extend(texture_descriptor_pairs::all());
    for case in resource_facts::all() {
        cases.push(Box::new(case));
    }
    for case in texture_views::all() {
        cases.push(Box::new(case));
    }
    cases.push(Box::new(command_queues::queue_slots()));
    for case in device_queries::all() {
        cases.push(Box::new(case));
    }
    for case in texture_accesses::all() {
        cases.push(Box::new(case));
    }
    for case in snorm_tile_store::all() {
        cases.push(Box::new(case));
    }
    for case in color_write_masks::all() {
        cases.push(Box::new(case));
    }
    for case in topology_classes::all() {
        cases.push(Box::new(case));
    }
    for case in alpha_coverage_pairs::all() {
        cases.push(Box::new(case));
    }
    for case in blend_sweeps::all() {
        cases.push(Box::new(case));
    }
    for case in blend_interactions::all() {
        cases.push(Box::new(case));
    }
    for case in visibility::all() {
        cases.push(Box::new(case));
    }
    for case in visibility_fetches::all() {
        cases.push(Box::new(case));
    }
    for case in textures::all() {
        cases.push(Box::new(case));
    }
    for case in handler_waits::all() {
        cases.push(Box::new(case));
    }
    cases.push(Box::new(shared_events::rising_value()));
    cases.push(Box::new(shared_events::handle_round_trip()));
    cases.extend(
        event_orders::all()
            .into_iter()
            .map(|case| Box::new(case) as Box<dyn Case>),
    );
    cases.push(Box::new(host_writes::HostWritesBehindAWait));
    cases.extend(
        fence_orders::all()
            .into_iter()
            .map(|case| Box::new(case) as Box<dyn Case>),
    );
    cases.push(Box::new(scheduled_handlers::handler_order()));
    cases.push(Box::new(scheduled_handlers::WithAnEncoderOpen));
    cases.extend(chroma_pairs::all());
    cases.extend(ycbcr_textures::all());
    for case in two_plane_usages::all() {
        cases.push(Box::new(case));
    }
    for case in ycbcr_minify::all() {
        cases.push(Box::new(case));
    }
    cases.extend(ycbcr_gathers::all());
    cases.extend(ycbcr_plane_samples::all());
    cases.extend(ycbcr_plane_targets::all());
    cases.extend(ycbcr_ten_bit_codes::all());
    cases.extend(ycbcr_converted_targets::all());
    cases.extend(xr10_surface_planes::all());
    cases.extend(compute_threadgroups::all());
    cases.extend(buffer_blits::all());
    cases.extend(blit_encoder_commands::all());
    cases.extend(compute_encoder_commands::all());
    cases.extend(attribute_strides::all());
    cases.extend(vertex_attribute_strides::all());
    cases.extend(vertex_stride_binds::all());
    cases.push(Box::new(vertex_offset_misaligned::VertexOffsetMisaligned));
    cases.extend(vertex_fetch_reach::all());
    cases.extend(vertex_constant_step::all());
    cases.extend(vertex_step_rate::all());
    cases.extend(stage_in_unread::all());
    cases.extend(blit_indirect_commands::all());
    cases.push(Box::new(blit_draw_commands::BlitDrawCommands));
    cases.push(Box::new(compute_heap_residency::heap_residency()));
    cases.extend(buffer_texture_blits::all());
    cases.extend(buffer_tails::all());
    cases.push(Box::new(texture_buffer_tails::TextureBufferTails));
    cases.extend(buffer_textures::all());
    cases.extend(buffer_sibling_reads::all());
    cases.extend(buffer_target_clears::all());
    cases.push(Box::new(host_detach::detach_in_a_completed_handler()));
    cases.extend(host_page_writes::all());
    cases.extend(buffer_depth_samples::all());
    cases.extend(simdgroup_lockstep::all());
    for case in sparse_tiles::all() {
        cases.push(Box::new(case));
    }
    for case in sparse_heaps::all() {
        cases.push(Box::new(case));
    }
    cases.extend(sparse_mappings::all());
    cases.extend(command_buffer_facts::all());
    cases.extend(command_buffer_errors::all());
    cases.extend(empty_command_buffers::all());
    cases.extend(managed_naming::all());
    cases.extend(tiled_textures::all());
    cases.extend(fresh_contents::all());
    cases.extend(sample_positions::all());
    cases.extend(sample_position_reads::all());
    cases.extend(
        fetch_ordered::all()
            .into_iter()
            .map(|case| Box::new(case) as Box<dyn Case>),
    );
    cases.push(Box::new(fetch_commands::FetchCommands));
    cases.extend(
        srgb_fetch::all()
            .into_iter()
            .map(|case| Box::new(case) as Box<dyn Case>),
    );
    cases.extend(
        shader_stencil::all()
            .into_iter()
            .map(|case| Box::new(case) as Box<dyn Case>),
    );
    cases.push(Box::new(shader_stencil::counted()));

    for case in extended_swizzles::all() {
        cases.push(Box::new(case));
    }
    for case in shared_exponent_storage::all() {
        cases.push(Box::new(case));
    }
    for case in shared_exponent_draws::all() {
        cases.push(Box::new(case));
    }
    cases.push(Box::new(srgb_storage_writes::SrgbStorageWrites));
    cases.push(Box::new(block_writes_only::BlockWritesOnlyWrites));
    cases.push(Box::new(sparse_status::SparseStatusPlain));
    cases.push(Box::new(sparse_read_through::SparseReadThrough));
    cases.push(Box::new(
        srgb_storage_fragment_writes::SrgbStorageFragmentWrites,
    ));
    cases.push(Box::new(storage_alias_writes::StorageAliasWrites));
    cases.extend(norm_storage_writes::NormStorageWrites::all());
    cases.extend(texel_swizzles::all());
    cases.extend(texel_views::all());
    for case in swizzled_storage::all() {
        cases.push(Box::new(case));
    }
    cases.extend(rotated_targets::all());
    cases.extend(rotated_planes::all());
    for case in sampler_filtering::all() {
        cases.push(Box::new(case));
    }
    cases.extend(sampler_bind_clamps::all());
    cases.extend(sampler_crossings::boxed());
    cases.extend(one_level_filters::all());
    cases.extend(slot_argument_samplers::all());
    cases.extend(padded_plane_handles::all());
    cases.extend(render_chains::boxed());
    cases.extend(compute_render_chains::boxed());
    cases.extend(draw_state_changes::boxed());
    cases.extend(render_state::all());
    cases.extend(render_draw_forms::all());
    cases.extend(primitive_type_crossings::boxed());
    cases.extend(line_multisample_coverage::all());
    cases.extend(render_depth_stencil_state::all());
    cases.extend(depth_stencil_space::all());
    cases.extend(depth_resolve_pairs::all());
    cases.extend(stencil_resolve_pairs::all());
    cases.extend(stencil_beside_depth_samples::all());
    cases.extend(stencil_resolved_sample::all());
    cases.push(Box::new(resolve_one_aspect::ResolveOneAspect));
    cases.extend(layered_targets::all());
    cases.extend(pass_attachment_pairs::all());
    cases.extend(pass_bound_pairs::all());
    cases.extend(pass_sequence_actions::all());
    cases.push(Box::new(resolve_read_only::ResolveReadOnly));
    cases.extend(resolve_then_load::all());
    cases.extend(pass_start_reads::all());
    cases.extend(attached_depth_reads::all());
    cases.extend(vertex_attachment_reads::all());
    cases.extend(usage_flags::all());
    cases.extend(write_after_read::all());
    cases.push(Box::new(pass_unattached_colors::PassUnattachedColor));
    cases.push(Box::new(pass_unattached_between::PassUnattachedBetween));
    cases.extend(render_residency::all());
    cases.extend(frame_chains::boxed());
    cases.extend(shared_creator_formats::all());
    cases.extend(read_write_tiers::all());
    for case in vector_word_phases::all() {
        cases.push(Box::new(case));
    }
    cases.push(Box::new(buffer_bind_off_alignment::BufferBindOffAlignment));
    cases.push(Box::new(threadgroup_start::ThreadgroupStart));
    cases.push(Box::new(imageblock_sizes::ImageblockSizes));
    cases.push(Box::new(
        imageblock_slice_past_grid::ImageblockSlicePastGrid,
    ));
    cases.push(Box::new(nan_integer_conversions::NanIntegerConversions));
    cases.push(Box::new(function_constants_half3::FunctionConstantsHalf3));
    for case in function_constant_setters::all() {
        cases.push(Box::new(case));
    }
    for case in edge_functions::all() {
        cases.push(Box::new(case));
    }
    cases.push(Box::new(bicubic_texel_classes::BicubicTexelClasses));
    cases.extend(viewport_cuts::all());
    cases.extend(viewport_maps::all());
    cases
}

/// The case named `name`, where the suite holds one.
pub fn named(name: &str) -> Option<Box<dyn Case>> {
    all().into_iter().find(|case| case.name() == name)
}
