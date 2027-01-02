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
//! `tests::the_runtime_side_states_each_field_as_itself`.

pub mod alpha_coverage_pairs;
pub mod alpha_to_one_formats;
pub mod api_probes;
pub mod argument_encoder_crossings;
pub mod argument_encoders;
pub mod argument_graphs;
pub mod argument_slices;
pub mod argument_turns;
pub mod asked_again;
pub mod asked_more;
pub mod asked_once;
pub mod astc_pictures;
pub mod astc_shapes;
pub mod astc_textures;
pub mod attached_depth_reads;
pub mod attachments_by_lot;
pub mod attribute_choices;
pub mod attribute_classes;
pub mod attribute_formats;
pub mod attribute_strides;
pub mod authored_draws;
pub mod beside_writes;
pub mod bicubic_formats;
pub mod bicubic_samples;
pub mod bicubic_texel_classes;
pub mod binary_archives;
pub mod bindings_by_lot;
pub mod blend_interactions;
pub mod blend_sweeps;
pub mod blit_draw_commands;
pub mod blit_encoder_commands;
pub mod blit_indirect_commands;
pub mod block_heaps;
pub mod block_writes_only;
pub mod border_swizzles;
pub mod buffer_bind_off_alignment;
pub mod buffer_blits;
pub mod buffer_depth_samples;
pub mod buffer_hand_overs;
pub mod buffer_sibling_reads;
pub mod buffer_tails;
pub mod buffer_target_clears;
pub mod buffer_texture_blits;
pub mod buffer_texture_turns;
pub mod buffer_textures;
mod by_lot;
pub mod chain_probes;
pub mod chroma_pairs;
pub mod color_attachment_maps;
pub mod color_chains;
pub mod color_hand_overs;
pub mod color_write_masks;
pub mod command_buffer_errors;
pub mod command_buffer_facts;
pub mod command_edits_by_lot;
pub mod command_frames;
pub mod command_pipelines;
pub mod command_queues;
pub mod command_state_orders;
pub mod commands_behind_draws;
pub mod compositor_frames;
pub mod compositor_layers;
pub mod compressed_blits;
pub mod compressed_decode;
pub mod compressed_moves;
pub mod compressed_render_targets;
pub mod compressed_small_levels;
pub mod compressed_views;
pub mod compute_encoder_commands;
pub mod compute_heap_residency;
pub mod compute_orders;
pub mod compute_pipeline_descriptors;
pub mod compute_render_chains;
pub mod compute_threadgroups;
pub mod consumers_calls;
pub mod copies_between_draws;
pub mod copies_by_lot;
pub mod copies_past_an_edge;
pub mod copy_offsets;
pub mod copy_out_strides;
pub mod counted_limits;
pub mod cube_reads;
pub mod debug_info_library;
pub mod decoder_outputs;
pub mod denormal_word_fetches;
pub mod depth_clear_codes;
pub mod depth_colour_reads;
pub mod depth_hand_overs;
pub mod depth_layers;
pub mod depth_level_writes;
pub mod depth_past_range;
pub mod depth_past_unit;
pub mod depth_pyramids;
pub mod depth_qualifiers;
pub mod depth_resolve_pairs;
pub mod depth_stencil_copies;
pub mod depth_stencil_space;
pub mod depth_texel_reads;
pub mod descriptor_array_writes;
pub mod device_counts;
pub mod device_queries;
pub mod discard_hoist;
pub mod draw_facts;
pub mod draw_offsets;
pub mod draw_state_changes;
pub mod drawn_by_lot;
pub mod drawn_mipmaps;
pub mod drawn_objects;
pub mod drawn_shapes;
pub mod drawn_textures;
pub mod drawn_words;
pub mod dynamic_libraries;
pub mod edge_functions;
pub mod empty_command_buffers;
pub mod encoded_command_forms;
pub mod encoder_defaults;
pub mod encoders_by_lot;
pub mod enqueued_orders;
pub mod etc_pictures;
pub mod etc_textures;
pub mod event_orders;
pub mod extended_range_blends;
pub mod extended_range_borders;
pub mod extended_range_depths;
pub mod extended_range_fetch;
pub mod extended_range_gamut;
pub mod extended_range_gradients;
pub mod extended_range_multiply;
pub mod extended_range_offsets;
pub mod extended_range_plane_pair;
pub mod extended_range_planes;
pub mod extended_range_slices;
pub mod extended_range_targets;
pub mod extended_range_two_planes;
pub mod extended_swizzles;
pub mod failed_stencil_tests;
pub mod fence_orders;
pub mod fetch_commands;
pub mod fetch_ordered;
pub mod fixture_draws;
pub mod fixture_programs;
pub mod fold_frames;
pub mod format_copies;
pub mod format_footprints;
pub mod forms_some_devices_refuse;
pub mod fragment_imageblock_reflection;
pub mod frame_chains;
pub mod frame_queues;
pub mod frame_rounds;
pub mod frame_steps;
pub mod frame_targets;
pub mod freed_targets;
pub mod fresh_contents;
pub mod fresh_pipelines;
pub mod function_bindings;
pub mod function_blends;
pub mod function_constant_setters;
pub mod function_constants_half3;
pub mod function_facts;
pub mod functions_by_lot;
pub mod functions_linked_by_lot;
pub mod functions_specialized_by_lot;
pub mod gpu_frames;
pub mod half_derivatives;
pub mod half_level_clamps;
pub mod half_output_blends;
pub mod half_read_nans;
pub mod half_storage_writes;
pub mod half_texel_nans;
pub mod half_write_nans;
pub mod handle_levels;
pub mod handle_writes_by_commands;
pub mod handler_probes;
pub mod handler_waits;
pub mod heap_facts;
pub mod heap_first_uses;
pub mod heap_metal_sizes;
pub mod heap_places;
pub mod heap_plane_targets;
pub mod heap_pointers;
pub mod host_detach;
pub mod host_page_writes;
pub mod host_rings;
pub mod host_texels;
pub mod host_writes;
pub mod imageblock_cells;
pub mod imageblock_lanes;
pub mod imageblock_sizes;
pub mod imageblock_slice_past_grid;
pub mod imageblock_slices;
pub mod indirect_command_changes;
pub mod indirect_command_depth;
pub mod indirect_command_states;
pub mod indirect_commands;
pub mod indirect_private_types;
pub mod indirect_ranges;
pub mod int_attributes;
pub mod integer_color_outputs;
pub mod integer_storage_writes;
pub mod interpolant_types;
pub mod kernel_encoded_commands;
pub mod kernel_encoded_dispatches;
pub mod kernel_words;
pub mod large_overs;
pub mod late_aspect_stores;
pub mod layered_attachment_reads;
pub mod layered_targets;
pub mod layouts_by_lot;
pub mod left_out_samples;
pub mod less_used_forms;
pub mod level_queries;
pub mod level_sizes;
pub mod library_facts;
pub mod line_multisample_coverage;
pub mod linked_frames;
pub mod linked_functions;
pub mod long_command_buffers;
pub mod long_copies;
pub mod long_threadgroups;
pub mod made_patches;
pub mod managed_draws;
pub mod managed_first_bytes;
pub mod managed_naming;
pub mod many_command_buffers;
pub mod many_draws;
pub mod math_routines;
pub mod memory_probes;
pub mod mesh_barriers;
pub mod mesh_clip_distances;
pub mod mesh_commands;
pub mod mesh_depth_bias;
pub mod mesh_draws;
pub mod mesh_draws_beside_a_plane;
pub mod mesh_frames;
pub mod mesh_ids_and_indices;
pub mod mesh_lines;
pub mod mesh_members;
pub mod mesh_narrower_inputs;
pub mod mesh_object_lengths;
pub mod mesh_partial_barriers;
pub mod mesh_pipeline_descriptors;
pub mod mesh_pipeline_reflection;
pub mod mesh_point_sizes;
pub mod mesh_primitives;
pub mod mesh_resources;
pub mod mesh_simd_groups;
pub mod meshes_by_lot;
pub mod metadata_answers;
pub mod metadata_draws;
pub mod mip_chains;
pub mod mixed_encoders_by_lot;
pub mod multisample_reads;
pub mod nan_integer_conversions;
pub mod nearest_positions;
pub mod nil_layers;
pub mod nil_texture_slots;
pub mod norm_specials;
pub mod norm_storage_writes;
pub mod objects_let_go;
pub mod once_set_bindings;
pub mod one_level_filters;
pub mod one_pass_limits;
pub mod open_gl_passes;
pub mod opencl_arguments;
pub mod opencl_functions;
pub mod opencl_kernels;
pub mod opencl_types;
pub mod option_pairs;
pub mod order_probes;
pub mod own_color_types;
pub mod own_target_reads;
pub mod padded_blends;
pub mod padded_plane_handles;
pub mod pass_attachment_pairs;
pub mod pass_bound_pairs;
pub mod pass_bytes;
pub mod pass_company;
pub mod pass_nil_attachments;
pub mod pass_sequence_actions;
pub mod pass_start_reads;
pub mod pass_unattached_between;
pub mod pass_unattached_colors;
pub mod passes_by_lot;
pub mod patch_frames;
pub mod payloads_by_lot;
pub mod pipeline_descriptors;
pub mod pipeline_facts;
pub mod pipeline_functions;
pub mod pipeline_handlers;
pub mod pipeline_limits;
pub mod pipeline_option_reflection;
pub mod pipeline_options;
pub mod pipeline_reflection;
pub mod pipelines_made_or_not;
pub mod pixel_downscales;
pub mod pixel_samplers;
pub mod place_actions;
pub mod plane_textures;
pub mod primitive_places;
pub mod primitive_type_crossings;
pub mod primitives_by_lot;
pub mod private_render_state;
pub mod program_probes;
pub mod program_scope_answers;
pub mod programs;
pub mod pull_model_reads;
pub mod pvrtc_cpu_order;
pub mod pvrtc_rows;
pub mod pyramid_steps;
pub mod quad_handles;
pub mod quad_helpers;
pub mod queue_orders;
pub mod quiet_words;
pub mod rate_map_decoders;
pub mod rate_map_degenerate_forms;
pub mod rate_map_sweeps;
pub mod rate_maps;
pub mod ray_functions;
pub mod read_through;
pub mod read_write_tiers;
pub mod reading_passes;
pub mod reads_by_format;
pub mod reconvergence;
pub mod reflection_answers;
pub mod refusals;
pub mod refused_constants;
pub mod render_chains;
pub mod render_depth_stencil_state;
pub mod render_draw_forms;
pub mod render_pass_descriptors;
pub mod render_passes;
pub mod render_residency;
pub mod render_state;
pub mod renderer_frames;
pub mod renderer_passes;
pub mod repeated_work;
pub mod resolve_one_aspect;
pub mod resolve_read_only;
pub mod resolve_then_load;
pub mod resource_facts;
pub mod resource_probes;
pub mod rgb10a2_srgb;
pub mod rgbx_targets;
pub mod rotated_planes;
pub mod rotated_targets;
pub mod sample_fills;
pub mod sample_interpolants;
pub mod sample_position_reads;
pub mod sample_positions;
pub mod sample_turns;
mod sample_words;
pub mod sampled_shapes;
pub mod sampler_bind_clamps;
pub mod sampler_crossings;
pub mod sampler_filtering;
pub mod sampler_turns;
pub mod scene_frames;
pub mod scheduled_handlers;
pub mod screen_kinds;
pub mod screen_memory;
pub mod screen_sized;
pub mod screen_video;
pub mod second_outputs;
pub mod seldom_forms;
pub mod seldom_loads;
pub mod seldom_words;
pub mod self_pointing_structs;
pub mod shader_calls;
pub mod shader_command_encoders;
pub mod shader_handles;
pub mod shader_linked;
pub mod shader_meshes;
pub mod shader_patches;
pub mod shader_stencil;
pub mod shader_words;
pub mod shared_creator_formats;
pub mod shared_events;
pub mod shared_exponent_draws;
pub mod shared_exponent_storage;
pub mod short_arms;
pub mod side_by_side;
pub mod signed_remainders;
pub mod simdgroup_lockstep;
pub mod slot_argument_samplers;
pub mod snorm_tile_store;
pub mod sparse_heaps;
pub mod sparse_mappings;
pub mod sparse_read_through;
pub mod sparse_status;
pub mod sparse_tiles;
pub mod split_passes;
pub mod srgb_fetch;
pub mod srgb_storage_fragment_writes;
pub mod srgb_storage_writes;
pub mod stage_fences;
pub mod stage_frames;
pub mod stage_in_regions;
pub mod stage_in_unread;
pub mod stage_words;
pub mod stages_by_lot;
pub mod stencil_beside_depth_samples;
pub mod stencil_resolve_pairs;
pub mod stencil_resolved_sample;
pub mod stencils_and_reads;
pub mod stencils_beside_colours;
pub mod stitched_functions;
pub mod storage_alias_writes;
pub mod stored_fragments;
pub mod streamed_textures;
pub mod surface_composites;
pub mod surface_fills;
pub mod surface_targets;
pub mod surface_textures;
pub mod surface_turns;
pub mod surface_views;
pub mod switch_arms;
pub mod swizzled_storage;
pub mod table_draws;
pub mod table_frames;
pub mod target_rounds;
pub mod target_views;
pub mod tessellation_crossings;
pub mod tessellation_rendered;
pub mod tessellation_sweeps;
pub mod texel_swizzle_stages;
pub mod texel_swizzles;
pub mod texel_views;
pub mod texel_words;
pub mod texture_accesses;
pub mod texture_buffer_fills;
pub mod texture_buffer_tails;
pub mod texture_descriptor_pairs;
pub mod texture_fence_turns;
pub mod texture_fills;
pub mod texture_forms;
pub mod texture_hand_overs;
pub mod texture_programs;
pub mod texture_regions;
pub mod texture_routes;
pub mod texture_uses;
pub mod texture_view_casts;
pub mod texture_views;
pub mod textures;
pub mod textures_by_lot;
pub mod textures_not_made;
pub mod textures_written_by_lot;
pub mod threadgroup_start;
pub mod threads_by_lot;
pub mod tile_pipeline_descriptors;
pub mod tile_pipeline_reflection;
pub mod tile_threadgroups;
pub mod tiled_textures;
pub mod topology_classes;
pub mod translated_frames;
pub mod triangle_layers;
pub mod two_plane_copies;
pub mod two_plane_heap_blits;
pub mod two_plane_samples;
pub mod two_plane_usages;
pub mod unmatched_varyings;
pub mod unset_descriptors;
pub mod updated_texels;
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
pub mod vertex_unread_attributes;
pub mod video_frames;
pub mod view_pairs;
pub mod viewport_cuts;
pub mod viewport_ends;
pub mod viewport_maps;
pub mod views_by_lot;
pub mod visibility;
pub mod visibility_counts;
pub mod visibility_fetches;
pub mod visibility_targets;
pub mod visible_tables;
pub mod volume_frames;
pub mod whole_copy_aliases;
pub mod whole_copy_pairs;
pub mod whole_programs;
pub mod wide_int_attributes;
pub mod wide_points;
pub mod word_texels;
pub mod words_and_slots;
pub mod words_beside_texels;
pub mod worked_words;
pub mod write_after_read;
pub mod written_arguments;
pub mod written_buffers;
pub mod xr10_surface_planes;
pub mod ycbcr_bytes;
pub mod ycbcr_converted_targets;
pub mod ycbcr_gathers;
pub mod ycbcr_layouts;
pub mod ycbcr_minify;
pub mod ycbcr_plane_samples;
pub mod ycbcr_plane_targets;
pub mod ycbcr_ten_bit_codes;
pub mod ycbcr_textures;

use crate::case::Case;

/// Every case of the suite, in the order the report lists them.
pub fn all() -> Vec<Box<dyn Case>> {
    let families: Vec<Vec<Box<dyn Case>>> = vec![
        boxed(pass_bytes::all()),
        boxed([indirect_private_types::private_type_getters()]),
        indirect_command_depth::boxed(),
        indirect_commands::boxed(),
        indirect_ranges::boxed(),
        kernel_encoded_commands::all(),
        boxed(command_pipelines::all()),
        shader_patches::all(),
        shader_meshes::all(),
        encoded_command_forms::all(),
        shader_command_encoders::all(),
        mesh_primitives::all(),
        written_arguments::all(),
        boxed(math_routines::all()),
        boxed([signed_remainders::case()]),
        boxed(kernel_words::all()),
        boxed(stage_words::all()),
        boxed([rate_map_decoders::RateMapDecoder]),
        boxed([imageblock_cells::ImageblockCells]),
        boxed([mesh_members::MeshMembers]),
        boxed([ushort_grid::case()]),
        boxed([half_derivatives::case()]),
        boxed([
            stage_in_regions::stage_in_region_clamps(),
            stage_in_regions::stage_in_region_unset(),
        ]),
        boxed([stage_in_regions::StageInRegionReads]),
        boxed([stage_in_regions::StageInRegionWritten]),
        boxed(compressed_decode::all()),
        boxed(etc_textures::all()),
        boxed(astc_textures::all()),
        compressed_render_targets::all(),
        boxed(argument_encoders::all()),
        boxed(argument_encoder_crossings::all()),
        boxed(function_bindings::all()),
        boxed(opencl_arguments::all()),
        boxed(opencl_functions::all()),
        boxed(opencl_kernels::all()),
        boxed(opencl_types::all()),
        boxed(function_facts::all()),
        boxed(reflection_answers::all()),
        boxed(program_scope_answers::all()),
        boxed(program_scope_answers::encoded()),
        boxed(metadata_answers::all()),
        boxed(metadata_draws::all()),
        boxed(library_facts::all()),
        boxed(pipeline_facts::all()),
        boxed(pipeline_options::all()),
        boxed(visible_tables::all()),
        boxed(table_draws::all()),
        boxed(pipeline_functions::all()),
        boxed(pipeline_descriptors::all()),
        boxed(pipeline_handlers::all()),
        boxed(pipeline_option_reflection::all()),
        boxed(binary_archives::all()),
        boxed(bindings_by_lot::all()),
        boxed(stages_by_lot::all()),
        boxed(stage_fences::all()),
        boxed(command_edits_by_lot::all()),
        boxed(payloads_by_lot::all()),
        boxed(command_state_orders::all()),
        boxed(meshes_by_lot::all()),
        boxed(dynamic_libraries::all()),
        boxed(compute_pipeline_descriptors::all()),
        boxed(tile_pipeline_descriptors::all()),
        boxed(mesh_pipeline_descriptors::all()),
        boxed(tile_pipeline_reflection::all()),
        boxed(fragment_imageblock_reflection::all()),
        boxed(mesh_pipeline_reflection::all()),
        boxed(render_pass_descriptors::all()),
        boxed(compressed_blits::all()),
        boxed(compressed_moves::all()),
        boxed(compressed_small_levels::all()),
        boxed(compressed_views::all()),
        boxed(pvrtc_rows::all()),
        boxed(pvrtc_cpu_order::all()),
        boxed(level_sizes::all()),
        boxed(border_swizzles::all()),
        boxed(format_copies::all()),
        boxed([depth_stencil_copies::DepthStencilCopies]),
        boxed([copy_out_strides::CopyOutStrides]),
        boxed([copy_offsets::CopiesAtOddOffsets]),
        boxed([copies_past_an_edge::CopiesPastAnEdge]),
        boxed(nearest_positions::all()),
        boxed(wide_points::all()),
        boxed(primitive_places::all()),
        boxed([depth_clear_codes::DepthClearCodes]),
        boxed(depth_past_range::all()),
        boxed([sample_interpolants::SampleInterpolants]),
        boxed(depth_qualifiers::all()),
        boxed(discard_hoist::all()),
        boxed(reconvergence::all()),
        boxed(quad_helpers::all()),
        boxed(int_attributes::all()),
        boxed(wide_int_attributes::all()),
        boxed(unmatched_varyings::all()),
        boxed(layered_attachment_reads::all()),
        boxed(vertex_formats::all()),
        tessellation_sweeps::boxed(),
        tessellation_crossings::boxed(),
        boxed(tessellation_rendered::all()),
        boxed(attribute_formats::all()),
        boxed([attribute_formats::ClassCrossings]),
        boxed(extended_range_planes::all()),
        boxed(depth_texel_reads::all()),
        boxed(depth_colour_reads::all()),
        boxed(extended_range_slices::all()),
        boxed(extended_range_two_planes::all()),
        boxed(two_plane_samples::all()),
        boxed(rgb10a2_srgb::all()),
        boxed(pixel_samplers::all()),
        boxed(pixel_samplers::subnormals()),
        boxed(pixel_downscales::all()),
        boxed(half_write_nans::all()),
        boxed(half_read_nans::all()),
        boxed(handle_levels::all()),
        boxed(read_through::all()),
        boxed(half_texel_nans::all()),
        boxed([denormal_word_fetches::all().remove(0)]),
        boxed(half_storage_writes::all()),
        boxed(integer_storage_writes::all()),
        boxed(integer_color_outputs::all()),
        boxed(half_output_blends::all()),
        extended_range_targets::all(),
        boxed(extended_range_blends::all()),
        boxed(extended_range_blends::raw_masked()),
        boxed(extended_range_borders::all()),
        boxed(extended_range_multiply::all()),
        boxed(extended_range_plane_pair::all()),
        boxed(extended_range_gamut::draws()),
        boxed(extended_range_gamut::unwritten()),
        boxed(extended_range_gamut::masked()),
        boxed(alpha_to_one_formats::all()),
        boxed(extended_range_gradients::draws()),
        boxed(own_target_reads::all()),
        boxed(padded_blends::all()),
        boxed(extended_range_fetch::all()),
        boxed([texture_buffer_fills::streams()]),
        boxed([texture_buffer_fills::groups()]),
        boxed([texture_buffer_fills::long_fills()]),
        boxed([two_plane_heap_blits::heap_blits()]),
        boxed([heap_plane_targets::HeapPlaneTargets]),
        boxed([two_plane_copies::row_blits()]),
        boxed([two_plane_copies::announced_row_blits()]),
        boxed([two_plane_copies::pad_fills()]),
        boxed(texture_fills::all()),
        boxed(texture_fills::heap_fill_runs()),
        boxed(sample_fills::all()),
        boxed(mesh_draws::all()),
        boxed([mesh_lines::MeshLines]),
        boxed([mesh_depth_bias::MeshDepthBias]),
        boxed([mesh_point_sizes::MeshPointSizes]),
        boxed(mesh_resources::all()),
        boxed([mesh_simd_groups::MeshSimdGroups]),
        boxed([mesh_object_lengths::MeshObjectLengths]),
        boxed([mesh_clip_distances::MeshClipDistances]),
        boxed([mesh_ids_and_indices::MeshIdsAndIndices]),
        boxed([mesh_narrower_inputs::MeshNarrowerInputs]),
        boxed(mesh_barriers::all()),
        boxed(mesh_partial_barriers::all()),
        boxed(pipeline_limits::all()),
        boxed([mesh_commands::own_state_commands()]),
        boxed([mesh_commands::unordered_draws()]),
        boxed([surface_fills::over_planes_and_buffers()]),
        surface_textures::all(),
        boxed(surface_views::all()),
        texture_view_casts::all(),
        boxed(rate_maps::all()),
        boxed(rate_map_sweeps::all()),
        boxed(rate_map_sweeps::parameter_data()),
        boxed(rate_map_degenerate_forms::all()),
        boxed(tile_threadgroups::all()),
        boxed(format_footprints::all()),
        boxed(heap_metal_sizes::all()),
        boxed(heap_first_uses::all()),
        boxed(heap_facts::all()),
        texture_descriptor_pairs::all(),
        boxed(resource_facts::all()),
        boxed(texture_views::all()),
        boxed([command_queues::queue_slots()]),
        boxed(device_queries::all()),
        boxed(texture_accesses::all()),
        boxed(snorm_tile_store::all()),
        boxed(color_write_masks::all()),
        boxed(topology_classes::all()),
        boxed(alpha_coverage_pairs::all()),
        boxed(blend_sweeps::all()),
        boxed(blend_interactions::all()),
        boxed(visibility::all()),
        boxed(visibility_counts::all()),
        boxed(visibility_fetches::all()),
        boxed(visibility_targets::all()),
        boxed(textures::all()),
        boxed(handler_waits::all()),
        boxed([shared_events::rising_value()]),
        boxed([shared_events::handle_round_trip()]),
        boxed(event_orders::all()),
        boxed([host_writes::HostWritesBehindAWait]),
        boxed([beside_writes::HostWritesBesideTheGpus]),
        boxed(fence_orders::all()),
        boxed([scheduled_handlers::handler_order()]),
        boxed([scheduled_handlers::WithAnEncoderOpen]),
        chroma_pairs::all(),
        ycbcr_textures::all(),
        boxed(ycbcr_bytes::all()),
        boxed(two_plane_usages::all()),
        boxed(ycbcr_minify::all()),
        ycbcr_gathers::all(),
        ycbcr_layouts::all(),
        ycbcr_plane_samples::all(),
        ycbcr_plane_targets::all(),
        ycbcr_ten_bit_codes::all(),
        ycbcr_converted_targets::all(),
        xr10_surface_planes::all(),
        compute_threadgroups::all(),
        buffer_blits::all(),
        blit_encoder_commands::all(),
        texture_programs::all(),
        texture_routes::all(),
        texture_uses::all(),
        compute_encoder_commands::all(),
        boxed(compute_orders::all()),
        boxed(self_pointing_structs::all()),
        boxed([self_pointing_structs::SelfPointingReflection]),
        boxed(linked_functions::all()),
        boxed([debug_info_library::DebugInfoLibrary]),
        boxed(debug_info_library::of_globals()),
        boxed(queue_orders::all()),
        boxed(refusals::all()),
        boxed(surface_turns::all()),
        boxed(memory_probes::all()),
        boxed(api_probes::all()),
        boxed(consumers_calls::all()),
        boxed(handler_probes::all()),
        boxed(resource_probes::all()),
        boxed(failed_stencil_tests::all()),
        boxed(freed_targets::all()),
        boxed(option_pairs::all()),
        boxed(order_probes::all()),
        boxed(program_probes::all()),
        boxed(chain_probes::all()),
        attribute_strides::all(),
        vertex_attribute_strides::all(),
        vertex_stride_binds::all(),
        vertex_offset_misaligned::all(),
        vertex_fetch_reach::all(),
        vertex_constant_step::all(),
        vertex_step_rate::all(),
        private_render_state::all(),
        open_gl_passes::all(),
        render_passes::all(),
        draw_facts::all(),
        boxed(pass_nil_attachments::all()),
        stage_in_unread::all(),
        blit_indirect_commands::all(),
        boxed([blit_draw_commands::BlitDrawCommands]),
        boxed([compute_heap_residency::heap_residency()]),
        buffer_texture_blits::all(),
        buffer_tails::all(),
        boxed([texture_buffer_tails::TextureBufferTails]),
        boxed([texture_fence_turns::TextureFenceTurns]),
        boxed([switch_arms::SwitchArms]),
        buffer_textures::all(),
        buffer_sibling_reads::all(),
        buffer_target_clears::all(),
        boxed([host_detach::detach_in_a_completed_handler()]),
        host_page_writes::all(),
        buffer_depth_samples::all(),
        simdgroup_lockstep::all(),
        boxed(sparse_tiles::all()),
        boxed(sparse_heaps::all()),
        sparse_mappings::all(),
        command_buffer_facts::all(),
        command_buffer_errors::all(),
        empty_command_buffers::all(),
        managed_first_bytes::all(),
        managed_naming::all(),
        boxed(drawn_objects::all()),
        boxed(reads_by_format::all()),
        boxed(plane_textures::all()),
        boxed(host_texels::all()),
        boxed(surface_targets::all()),
        boxed(surface_composites::all()),
        boxed(texture_regions::all()),
        boxed(depth_hand_overs::all()),
        boxed(texture_forms::all()),
        boxed(texture_hand_overs::all()),
        boxed(many_draws::all()),
        boxed(heap_places::all()),
        boxed(depth_past_unit::all()),
        boxed(textures_not_made::all()),
        boxed(compositor_frames::all()),
        boxed(renderer_frames::all()),
        boxed(compositor_layers::all()),
        boxed(renderer_passes::all()),
        boxed(video_frames::all()),
        boxed(gpu_frames::all()),
        boxed(scene_frames::all()),
        boxed(screen_sized::all()),
        boxed(screen_kinds::all()),
        boxed(screen_memory::all()),
        boxed(decoder_outputs::all()),
        boxed(host_rings::all()),
        boxed(stage_frames::all()),
        boxed(fresh_pipelines::all()),
        boxed(long_command_buffers::all()),
        boxed(objects_let_go::all()),
        boxed(table_frames::all()),
        boxed(linked_frames::all()),
        boxed(screen_video::all()),
        boxed(volume_frames::all()),
        boxed(many_command_buffers::all()),
        boxed(command_frames::all()),
        boxed(commands_behind_draws::all()),
        boxed(fold_frames::all()),
        boxed(mesh_frames::all()),
        boxed(patch_frames::all()),
        boxed(streamed_textures::all()),
        boxed(astc_pictures::all()),
        boxed(astc_shapes::all()),
        boxed(etc_pictures::all()),
        boxed(block_heaps::all()),
        boxed(translated_frames::all()),
        boxed(drawn_shapes::all()),
        boxed(frame_queues::all()),
        boxed(frame_rounds::all()),
        boxed(target_rounds::all()),
        boxed(indirect_command_states::all()),
        boxed(indirect_command_changes::all()),
        boxed(kernel_encoded_dispatches::all()),
        boxed(color_attachment_maps::all()),
        boxed(cube_reads::all()),
        boxed(long_threadgroups::all()),
        boxed(triangle_layers::all()),
        boxed(texel_words::all()),
        boxed(frame_steps::all()),
        boxed(frame_targets::all()),
        boxed(pass_company::all()),
        boxed(place_actions::all()),
        boxed(drawn_mipmaps::all()),
        boxed(sampled_shapes::all()),
        boxed(level_queries::all()),
        boxed(side_by_side::all()),
        boxed(mip_chains::all()),
        boxed(less_used_forms::all()),
        boxed(pipeline_reflection::all()),
        boxed(unset_descriptors::all()),
        boxed(managed_draws::all()),
        tiled_textures::all(),
        fresh_contents::all(),
        sample_positions::all(),
        sample_position_reads::all(),
        boxed(fetch_ordered::all()),
        boxed([fetch_commands::FetchCommands]),
        boxed([color_chains::ColorChains]),
        boxed([pyramid_steps::PyramidSteps]),
        depth_pyramids::all(),
        boxed(srgb_fetch::all()),
        boxed(shader_handles::all()),
        boxed(shader_words::all()),
        boxed(short_arms::all()),
        boxed(textures_by_lot::all()),
        boxed(functions_specialized_by_lot::all()),
        boxed(functions_linked_by_lot::all()),
        boxed(argument_graphs::all()),
        boxed(textures_written_by_lot::all()),
        boxed(threads_by_lot::all()),
        boxed(functions_by_lot::all()),
        boxed(programs::all()),
        boxed(fixture_programs::all()),
        boxed(fixture_draws::all()),
        boxed(authored_draws::all()),
        boxed(shader_calls::all()),
        boxed(shader_linked::all()),
        boxed(stitched_functions::all()),
        boxed(drawn_words::all()),
        boxed([drawn_words::PackedPipelines]),
        boxed(shader_stencil::all()),
        boxed([shader_stencil::counted()]),
        boxed(extended_swizzles::all()),
        boxed(shared_exponent_storage::all()),
        boxed(shared_exponent_draws::all()),
        boxed([srgb_storage_writes::SrgbStorageWrites]),
        boxed([block_writes_only::BlockWritesOnlyWrites]),
        boxed([sparse_status::SparseStatusPlain]),
        boxed([sparse_read_through::SparseReadThrough]),
        boxed([srgb_storage_fragment_writes::SrgbStorageFragmentWrites]),
        boxed([storage_alias_writes::StorageAliasWrites]),
        boxed(handle_writes_by_commands::all()),
        boxed(norm_specials::all()),
        norm_storage_writes::NormStorageWrites::all(),
        texel_swizzle_stages::all(),
        texel_swizzles::all(),
        texel_views::all(),
        boxed(swizzled_storage::all()),
        boxed(rgbx_targets::all()),
        rotated_targets::all(),
        rotated_planes::all(),
        boxed(sampler_filtering::all()),
        sampler_bind_clamps::all(),
        sampler_crossings::boxed(),
        one_level_filters::all(),
        slot_argument_samplers::all(),
        padded_plane_handles::all(),
        mesh_draws_beside_a_plane::all(),
        render_chains::boxed(),
        compute_render_chains::boxed(),
        draw_state_changes::boxed(),
        render_state::all(),
        render_draw_forms::all(),
        primitive_type_crossings::boxed(),
        line_multisample_coverage::all(),
        render_depth_stencil_state::all(),
        depth_stencil_space::all(),
        depth_resolve_pairs::all(),
        stencil_resolve_pairs::all(),
        stencil_beside_depth_samples::all(),
        stencil_resolved_sample::all(),
        boxed([resolve_one_aspect::ResolveOneAspect]),
        boxed([late_aspect_stores::LateAspectStores]),
        boxed(multisample_reads::all()),
        boxed(pull_model_reads::all()),
        boxed([whole_copy_pairs::WholeCopyPairs]),
        boxed([whole_copy_aliases::WholeCopyAliases]),
        boxed([vertex_unread_attributes::VertexUnreadAttributes]),
        attribute_classes::all(),
        target_views::all(),
        drawn_textures::all(),
        bicubic_formats::all(),
        bicubic_samples::all(),
        encoder_defaults::all(),
        buffer_hand_overs::all(),
        boxed([nil_texture_slots::NilTextureSlots]),
        boxed([descriptor_array_writes::DescriptorArrayWrites]),
        layered_targets::all(),
        pass_attachment_pairs::all(),
        pass_bound_pairs::all(),
        pass_sequence_actions::all(),
        boxed(resolve_read_only::all()),
        resolve_then_load::all(),
        pass_start_reads::all(),
        attached_depth_reads::all(),
        vertex_attachment_reads::all(),
        usage_flags::all(),
        write_after_read::all(),
        boxed([pass_unattached_colors::PassUnattachedColor]),
        boxed([pass_unattached_between::PassUnattachedBetween]),
        render_residency::all(),
        frame_chains::boxed(),
        shared_creator_formats::all(),
        read_write_tiers::all(),
        boxed(vector_word_phases::all()),
        boxed([buffer_bind_off_alignment::BufferBindOffAlignment]),
        boxed([threadgroup_start::ThreadgroupStart]),
        boxed([imageblock_sizes::ImageblockSizes]),
        boxed([imageblock_slice_past_grid::ImageblockSlicePastGrid]),
        boxed([nan_integer_conversions::NanIntegerConversions]),
        boxed([function_constants_half3::FunctionConstantsHalf3]),
        boxed(function_constant_setters::all()),
        boxed(edge_functions::all()),
        boxed(ray_functions::all()),
        boxed([bicubic_texel_classes::BicubicTexelClasses]),
        boxed(written_buffers::all()),
        boxed(argument_turns::all()),
        boxed(words_beside_texels::all()),
        boxed(reading_passes::all()),
        boxed(pipelines_made_or_not::all()),
        boxed(color_hand_overs::all()),
        boxed(sample_turns::all()),
        boxed(asked_once::all()),
        boxed(draw_offsets::all()),
        boxed(layouts_by_lot::all()),
        boxed(split_passes::all()),
        boxed(asked_again::all()),
        boxed(made_patches::all()),
        boxed(stored_fragments::all()),
        boxed(depth_layers::all()),
        boxed([depth_level_writes::DepthLevelWrites]),
        boxed(buffer_texture_turns::all()),
        boxed(enqueued_orders::all()),
        boxed(large_overs::all()),
        boxed(asked_more::all()),
        boxed(one_pass_limits::all()),
        boxed(attribute_choices::all()),
        boxed(repeated_work::all()),
        boxed(heap_pointers::all()),
        boxed(sampler_turns::all()),
        boxed(copies_between_draws::all()),
        second_outputs::all(),
        seldom_forms::all(),
        boxed(whole_programs::all()),
        quiet_words::all(),
        function_blends::all(),
        drawn_by_lot::all(),
        boxed(encoders_by_lot::all()),
        copies_by_lot::all(),
        views_by_lot::all(),
        boxed(attachments_by_lot::all()),
        boxed(primitives_by_lot::all()),
        boxed(mixed_encoders_by_lot::all()),
        boxed(passes_by_lot::all()),
        boxed(viewport_ends::all()),
        boxed(left_out_samples::all()),
        boxed(seldom_loads::all()),
        boxed(seldom_words::all()),
        boxed(stencils_and_reads::all()),
        boxed(stencils_beside_colours::all()),
        boxed(extended_range_depths::all()),
        boxed(words_and_slots::all()),
        boxed(word_texels::all()),
        boxed(worked_words::all()),
        boxed(imageblock_lanes::all()),
        boxed(imageblock_slices::all()),
        boxed(view_pairs::all()),
        boxed(counted_limits::all()),
        boxed(half_level_clamps::all()),
        boxed(device_counts::all()),
        boxed(nil_layers::all()),
        boxed(argument_slices::all()),
        boxed(extended_range_offsets::all()),
        boxed(own_color_types::all()),
        boxed(refused_constants::all()),
        boxed(long_copies::all()),
        boxed(quad_handles::all()),
        boxed(once_set_bindings::all()),
        boxed(forms_some_devices_refuse::all()),
        boxed(updated_texels::all()),
        boxed(interpolant_types::all()),
        viewport_cuts::all(),
        viewport_maps::all(),
    ];
    families.into_iter().flatten().collect()
}

/// `cases` as the suite holds them.
fn boxed<C: Case + 'static>(cases: impl IntoIterator<Item = C>) -> Vec<Box<dyn Case>> {
    let mut held: Vec<Box<dyn Case>> = Vec::new();
    for case in cases {
        held.push(Box::new(case));
    }
    held
}

/// The case named `name`, where the suite holds one.
pub fn named(name: &str) -> Option<Box<dyn Case>> {
    all().into_iter().find(|case| case.name() == name)
}
