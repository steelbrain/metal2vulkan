mod addresses;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod agreed;
mod ahead;
mod alias;
mod aliased_encoders;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod allocation_retries;
mod alpha_test;
mod argument_sampling;
mod argument_tier;
mod arrays;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod aside;
mod astc_unpack;
mod attached_depth_reads;
mod attachment_after_reads;
mod attachment_views;
mod away_ranges;
mod barycentrics;
mod beside_depth_reads;
mod beside_reads;
mod bicubic;
mod bicubic_draw;
mod bicubic_line;
mod bind_order;
mod bind_without_index;
mod blit;
mod blit_options;
mod block_moves;
mod block_takes;
mod border;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod budget;
mod buffer_accesses;
mod buffer_blocks;
mod buffer_makes;
mod cache;
#[cfg(unix)]
mod cache_folder;
mod capture_replay;
mod changed_between;
mod choice;
mod chosen_handles;
mod chosen_states;
mod chosen_strips;
mod chroma_makes;
mod chroma_pairs;
mod chroma_time;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod coded_blocks;
mod coherence;
mod coherent_texels;
pub(crate) mod command;
mod command_dispatch;
mod command_functions;
mod command_states;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod completion_orders;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod completion_threads;
mod compute;
mod constant_data;
mod constant_views;
mod content_memo;
mod copies_of_two_bytes;
mod copy_cause;
mod copy_out;
mod copy_over;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod counter_sums;
mod cube_reads;
mod cube_views;
mod d3d11;
mod d3d11_reads;
mod declared_aliases;
mod declared_images;
mod deep_threadgroups;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod depth_copies;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod depth_levels;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod depth_planes;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod depth_stencil_copy;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod depth_stencil_route;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod depth_zeros;
mod device;
mod device_dma_buf;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod differences_held_at_zero;
mod disjoint_overs;
mod dispatch_tiles;
mod dma_buf_modifier;
mod dma_bufs;
pub(crate) mod draw;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod drawn_again;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod drawn_clears;
mod driver_bugs;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod dynamic;
mod each_pixel;
mod early_stages;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod encoded_ahead;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod enqueued_orders;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod event_values;
mod execution_width;
mod export;
pub(crate) mod exported_overs;
mod extended_borders;
mod extended_contents;
mod extended_range;
mod failed_draws;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod failed_records;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod failed_submits;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod failed_waits;
mod fault;
mod feature_enables;
mod fence;
mod fetch;
mod filter_nest;
mod first_compile;
mod first_use_sites;
mod flat_center;
mod float_depth;
mod floor;
mod formed_makes;
mod fragment_atomics;
mod frame_counts;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod free_windows;
mod function_tables;
mod gpu_span;
mod half_fma;
mod half_rounding;
mod half_simd_reductions;
mod handed_back;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod handle_levels;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod handler_lines;
mod hazard;
mod heap;
mod heap_alias;
mod heap_atomics;
mod heap_levels;
mod held_loop_reads;
mod host_in_place;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod host_limit;
mod idle;
mod image_reads;
mod imageblock;
mod import;
mod import_overs;
mod import_replay;
mod imported_aliases;
mod in_place_reads;
mod in_place_views;
mod indirect;
mod indirect_placed;
mod inline_barriers;
mod instance_calls;
mod instances;
mod interleave;
mod interpolation;
mod interpolation_exact;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod joins_left_empty;
mod kept;
mod kept_alpha;
mod kept_libraries;
mod kernel_map;
mod kernel_variants;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod kernels;
mod large;
mod large_overs;
mod last_used;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod late_ends;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod later;
mod later_attachment_reads;
mod later_cells;
mod layer_reads;
mod layered;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod layouts;
mod level_queries;
mod library_parts;
mod line_bytes;
mod line_first_draw;
mod line_first_draw_cost;
mod linear_planes;
mod linear_view_atomics;
mod loaded_pointer_ends;
mod lock_spread;
#[cfg(m2v_gpu)]
mod locks;
mod loop_regions;
mod loops;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod lost_clears;
mod lost_progress;
mod lost_writes;
mod lowered;
mod made;
mod main_cells;
mod make_parts;
mod maker_yield;
mod managed;
mod managed_settle;
mod many_states;
mod memory;
mod memory_after_reads;
mod memoryless;
mod mesh_commands;
mod mesh_draw;
mod mesh_state;
mod min_lod;
mod mipmaps;
mod mismatched_varyings;
mod moltenvk_semaphores;
mod moments;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod moves_within_a_buffer;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod multisample_bytes;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod multisample_colour_bytes;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod multisample_copies;
mod narrow;
mod nil_slots;
mod no_attachment;
mod null_descriptor;
mod one_path;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod opencl_arguments;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod opencl_barriers;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod opencl_data;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod opencl_functions;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod opencl_kernels;
mod opencl_lines;
mod opencl_local;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod opencl_mode;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod opencl_shapes;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod opencl_swizzles;
mod opengl_mode;
mod over;
mod over_aliases;
mod over_attachment_backs;
mod over_causes;
mod over_reads;
mod over_writes;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod overflows;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod own_buffers;
mod padded_handles;
mod page_places;
mod partial_copies;
mod pass;
mod pass_barriers;
mod pass_counts;
mod pass_cut;
mod pass_join;
mod passes_apart;
mod past;
mod patch;
mod payload_flags;
mod pipeline_creations;
mod pipeline_libraries;
mod pixel_format_info;
mod pixel_interlock;
mod places;
mod plane_parts;
mod planned_copy_cause;
mod point_size_note;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod pointers_before_an_address;
mod pool_reach;
mod powr_of_zero_and_below;
mod present;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod primitive_restart;
mod private_arena;
mod private_overs;
mod private_sinks;
mod program;
mod provoking_vertex;
mod push_window;
mod pushed_texture_sizes;
mod quad_control;
mod query_only_textures;
mod queue_stage_barriers;
mod raster;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod reached_end;
mod read_write_tier;
mod readback;
mod reading_passes;
pub(crate) mod real_size;
mod real_size_overs;
mod real_size_renders;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod recorded_forms;
mod recorders;
mod reflection_answers;
mod refusal_basis;
mod releases_done;
mod render;
mod render_pass;
mod render_tables;
mod repeated_frames;
mod repeats;
mod replaces;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod reported_loss;
mod resolve;
mod restore_batch;
mod restore_over_imports;
mod restore_waits;
mod ring;
mod rows_ahead;
mod rows_attend;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod sample_interpolation;
mod sample_positions;
mod sampler;
mod sampler_biases;
mod sampling;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod second_outputs;
mod set_pools;
mod set_reuse;
mod settle;
mod shadow;
mod shadow_clear_twin;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod shared_functions;
mod signed_zeros;
mod simd_nan;
mod sites;
mod size_query_reads;
pub(crate) mod skips;
mod slot_argument_samplers;
mod slot_usage;
mod small_draws;
mod small_levels;
mod spill;
mod srgb_twin;
mod stage;
mod staging;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod stands;
mod state_answers;
mod state_ids;
mod stencil_export;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod stencil_over_freed;
mod stencil_values;
mod storage_alias;
mod storage_element;
mod storage_levels;
mod stored_slot_pointers;
mod subgroup_sizes;
mod submit_infos;
pub(crate) mod surface;
mod surface_chroma;
#[cfg(unix)]
mod surface_modifiers;
mod suspend;
mod swizzle;
mod take_split;
mod taken_bytes;
mod target_barriers;
mod texture;
mod texture_accesses;
mod texture_buffer_views;
mod texture_buffer_words;
mod texture_buffers;
mod texture_contents;
mod texture_facts;
mod texture_rows;
mod threadgroup_past;
mod threadgroup_step;
mod tiled_copies;
mod tiled_sources;
mod times;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod transient_resolve;
mod translate;
mod translator_fields;
mod turns;
mod two_plane_targets;
mod unattached_colors;
mod unfreed;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod unit_waits;
mod unnamed_types;
mod unpacked_heaps;
mod unpacked_shapes;
mod unpacked_textures;
mod unrasterized_any_pass;
mod unsubmitted;
mod upload;
mod usage_reads;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod validation;
mod vertex_attachment_reads;
mod vertex_strides;
mod view;
mod view_loop_reads;
mod viewports;
mod visibility;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod walked_structures;
mod wg_lattice;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod whole_copy_in;
mod whole_surfaces;
mod wide_lines;
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod widened_shifts;
mod word_sums;
mod word_targets;
mod word_texels;
mod words_beside_texels;
mod write_after_read;
mod xr_source_color;
mod xr_srgb_filter;
mod ycbcr_converted;
mod ycbcr_layouts;
mod ycbcr_planes;
mod ycbcr_render;

/// This crate's directory in the checkout ([`metal2vulkan_devtools::workspace_dir`]).
pub(crate) fn crate_dir() -> std::path::PathBuf {
    metal2vulkan_devtools::workspace_dir().join("crates/metal2vulkan-runtime")
}

/// Every product source file under `src/`, the tests excepted, with its path under `src/`, in
/// path order.
pub(crate) fn product_sources() -> Vec<(String, String)> {
    use std::path::{Path, PathBuf};
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
            .unwrap_or_else(|error| panic!("reading {}: {error}", dir.display()))
            .map(|entry| entry.expect("a directory entry").path())
            .collect();
        entries.sort();
        for path in entries {
            if path.is_dir() {
                if path.file_name().is_some_and(|name| name == "tests") {
                    continue;
                }
                walk(&path, out);
            } else if path.extension().is_some_and(|extension| extension == "rs") {
                out.push(path);
            }
        }
    }
    let root = crate_dir().join("src");
    let mut files = Vec::new();
    walk(&root, &mut files);
    assert!(!files.is_empty(), "no source under {}", root.display());
    files
        .into_iter()
        .map(|path| {
            let text = std::fs::read_to_string(&path)
                .unwrap_or_else(|error| panic!("reading {}: {error}", path.display()));
            let label = path
                .strip_prefix(&root)
                .unwrap_or(&path)
                .display()
                .to_string();
            (label, text)
        })
        .collect()
}

/// The instructions of SPIR-V module `words` after its five-word header, each its words from the
/// one that holds its word count and opcode; a count of 0 ends the walk.
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) fn spirv_instructions(words: &[u32]) -> Vec<&[u32]> {
    let mut out = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        if count == 0 || at + count > words.len() {
            break;
        }
        out.push(&words[at..at + count]);
        at += count;
    }
    out
}

/// The sampler indices of a test's states, whose kernels number no constexpr sampler: a read's
/// or a write's sampler takes nothing at its index. A kernel that numbers a constexpr sampler is
/// refused as one that reads what the test does not supply.
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) fn no_constexpr_samplers(
    samplers: &[crate::NumberedSampler],
) -> Result<Vec<u32>, crate::Error> {
    match samplers
        .iter()
        .any(|sampler| matches!(sampler, crate::NumberedSampler::Constexpr(_)))
    {
        true => Err(crate::Error::Unsupported(crate::Gap::KernelInput {
            kind: crate::KernelInputKind::ConstexprSampler,
        })),
        false => Ok(vec![0; samplers.len()]),
    }
}

/// Whether `device` keeps the parts of its pipeline cache in files, once the cache thread has
/// seeded it: none where its driver's data of an empty cache begins with no header
/// (`cache::usable_header`), as lavapipe's does, which is printed.
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) fn keeps_parts(name: &str, device: &crate::Device) -> bool {
    let caches = &device.core().caches;
    crate::tests::command::on_device::within("the seed", || caches.is_seeded());
    let kept = caches.open_file().is_some();
    if !kept {
        println!("{name}: its pipeline cache data begins with no header, so it keeps no part");
    }
    kept
}

/// Whether the driver of `physical` keeps what a pipeline creation compiles in its pipeline
/// cache: on a device on no cache directory, `make` makes a pipeline, and the cache's data grew.
/// A driver may keep nothing there, its data staying the header alone, as lavapipe of Mesa 26.0
/// does: then the runtime has nothing to write to a file, a stage fill's cache data makes no
/// pipeline, and this is printed.
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) fn keeps_creations(
    name: &str,
    physical: &crate::PhysicalDevice,
    make: impl FnOnce(&crate::Device),
) -> bool {
    let device = crate::Device::new(physical, crate::DeviceOptions::default())
        .unwrap_or_else(|error| panic!("{name}: {error}"));
    let core = device.core();
    crate::tests::command::on_device::within("the seed", || core.caches.is_seeded());
    let len = || {
        // SAFETY: the device is the caches'.
        unsafe { core.caches.data(&core.device) }.map_or(0, |data| data.len())
    };
    let before = len();
    make(&device);
    let after = len();
    if after <= before {
        println!(
            "{name}: its pipeline cache keeps nothing of a creation ({before} bytes of data before \
             it, {after} after), so it writes no part"
        );
    }
    after > before
}

/// Each physical device of the device cfg's kind the loader lists, with its name: CPU devices
/// under `m2v_cpu_icd`, the others under `m2v_gpu`. The legs pick one with `VK_DRIVER_FILES` and
/// `MESA_VK_DEVICE_SELECT`.
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) fn devices_of_the_cfgs_kind(
    instance: &crate::Instance,
) -> Vec<(String, crate::PhysicalDevice)> {
    let (_, vk_instance) = instance.raw();
    let physicals = instance.physical_devices().expect("the physical devices");
    physicals
        .into_iter()
        .filter_map(|physical| {
            // SAFETY: `physical` is one of `instance`'s.
            let properties = unsafe { vk_instance.get_physical_device_properties(physical.raw()) };
            let cpu = properties.device_type == ash::vk::PhysicalDeviceType::CPU;
            let name = properties
                .device_name_as_c_str()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default();
            (cpu == cfg!(m2v_cpu_icd)).then_some((name, physical))
        })
        .collect()
}
