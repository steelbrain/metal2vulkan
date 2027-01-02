//! What `tests/c/dump.c` prints of the C interface, printed of the translator's own. The names of
//! enumerators come from `Debug`, not from the C interface's tables.

use std::fmt::{Debug, Write};
use std::path::Path;

use translator::cache::{self, PipelineArtifact, PipelineKey};
use translator::device::{Device, DeviceDescription, EnableSet};
use translator::error::{Attachment, Capability, Error, Needs, Retry};
use translator::library::{FunctionConstantValue, FunctionConstantValues, FunctionStage, Library};
use translator::metal::{BlendFactor, ColorWriteMask, DataType, PixelFormat, VertexFormat};
use translator::pipeline::*;
use translator::Budget;

const NONE: u32 = u32::MAX;

/// The lines.
#[derive(Default)]
struct Dump(String);

/// A variant's name.
fn named(value: impl Debug) -> String {
    let name = format!("{value:?}");
    let end = name.find(|c: char| !c.is_ascii_alphanumeric());
    name[..end.unwrap_or(name.len())].to_owned()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Its first letter small: a feature as Vulkan writes it.
fn member(name: &str) -> String {
    name[..1].to_ascii_lowercase() + &name[1..]
}

impl Dump {
    fn line(&mut self, name: &str, value: impl std::fmt::Display) {
        writeln!(self.0, "{name} {value}").unwrap();
    }

    fn flag(&mut self, name: &str, value: bool) {
        self.line(name, u8::from(value));
    }

    fn slot_ref(&mut self, name: &str, slot: Option<SlotRef>) {
        let words = match slot {
            Some(slot) => format!("{} {} {}", named(slot.stage), named(slot.class), slot.index),
            None => "Other Other 0".to_owned(),
        };
        self.line(name, words);
    }

    fn enables(&mut self, name: &str, set: &EnableSet) {
        writeln!(self.0, "{name}").unwrap();
        for feature in &set.features {
            self.line("feature", member(&named(feature)));
        }
        for extension in &set.extensions {
            self.line("extension", vulkan_name(&named(extension)));
        }
    }

    fn device(&mut self, profile: &Path) -> Device {
        let json = std::fs::read_to_string(profile).unwrap();
        let description = DeviceDescription::from_khronos_json(&json, None).unwrap();
        let recommended = description.recommended_enables();
        self.enables("recommended", &recommended);
        let device = Device::from_queries(description.with_enabled(&recommended).unwrap()).unwrap();
        self.enables("required", &device.required_enables());
        self.line("fingerprint", hex(&device.profile_fingerprint()));
        let of = device.metal_properties();
        self.line("argument_buffers_tier", of.argument_buffers_tier.as_raw());
        self.line(
            "read_write_texture_tier",
            of.read_write_texture_tier.as_raw(),
        );
        self.line("max_texture_dimension_2d", of.max_texture_dimension_2d);
        self.line(
            "max_threadgroup_memory_length",
            of.max_threadgroup_memory_length,
        );
        self.line(
            "max_total_threads_per_threadgroup",
            of.max_total_threads_per_threadgroup,
        );
        for (axis, threads) in ["x", "y", "z"].iter().zip(of.max_threads_per_threadgroup) {
            self.line(&format!("max_threads_per_threadgroup.{axis}"), threads);
        }
        self.line("thread_execution_width", of.thread_execution_width);
        self.line("raster_sample_counts", of.raster_sample_counts.as_raw());
        self.flag(
            "supports_32bit_float_filtering",
            of.supports_32bit_float_filtering,
        );
        self.flag("supports_depth24_stencil8", of.supports_depth24_stencil8);
        self.line("max_buffer_length", of.max_buffer_length);
        device
    }

    fn error(&mut self, error: &Error) {
        self.line(
            "error",
            match error {
                Error::InvalidInput(_) => "InvalidInput",
                Error::InvalidDescriptor(_) => "InvalidDescriptor",
                Error::Unsupported(_) => "Unsupported",
                Error::LimitExceeded(_) => "LimitExceeded",
                Error::NeedsInput(_) => "NeedsInput",
                other => panic!("{other:?}"),
            },
        );
        self.line(
            "error.kind",
            match error {
                Error::InvalidInput(of) => named(&of.kind),
                Error::InvalidDescriptor(of) => named(of),
                Error::Unsupported(of) => named(&of.feature),
                Error::LimitExceeded(of) => named(of),
                Error::NeedsInput(of) => named(of),
                _ => String::new(),
            },
        );
        self.line("error.message", error);
        let unsupported = match error {
            Error::Unsupported(of) => Some(of),
            _ => None,
        };
        let feature = unsupported.map(|of| named(&of.feature));
        self.line("error.feature", feature.as_deref().unwrap_or("Other"));
        let basis = error.basis().map(named);
        self.line("error.basis", basis.as_deref().unwrap_or("Other"));
        let cause = unsupported.and_then(|of| of.cause.as_ref());
        self.line(
            "error.cause",
            cause.map_or(String::new(), |cause| format!("{cause:?}")),
        );
        let symbol = unsupported.and_then(|of| of.symbol.as_ref());
        self.line(
            "error.symbol",
            symbol.map_or(String::new(), ToString::to_string),
        );
        self.flag("error.retry", error.retry() == Retry::Later);
        if let Some(Needs::AnyOf(alternatives)) = unsupported.map(|of| &of.needs) {
            for (at, all) in alternatives.iter().enumerate() {
                self.line("error.alternative", at);
                for need in all.iter() {
                    self.line(
                        "error.need",
                        match need {
                            Capability::Feature(feature) => member(&named(feature)),
                            Capability::Extension(extension) => vulkan_name(&named(extension)),
                            other => format!("{other:?}"),
                        },
                    );
                }
            }
        }
        let at = match error {
            Error::InvalidInput(of) => Some(&of.at),
            Error::Unsupported(of) => of.location.as_ref(),
            _ => None,
        };
        let Some(at) = at else { return };
        let (function, metadata) = (at.in_function(), at.in_metadata());
        let kind = match (&function, &metadata, at.is_render_pipeline()) {
            (Some(_), ..) => 1,
            (_, Some(_), _) => 2,
            (.., true) => 3,
            _ => 0,
        };
        self.line("at.kind", kind);
        let name = (function.as_ref().map(|(name, ..)| name.to_string()))
            .or_else(|| metadata.as_ref()?.0.map(ToString::to_string));
        self.line("at.function", name.unwrap_or_default());
        let (block, instruction) =
            function.map_or((None, None), |(_, block, instruction)| (block, instruction));
        self.line("at.block", block.unwrap_or(NONE));
        self.line("at.instruction", instruction.unwrap_or(NONE));
        let argument = metadata.and_then(|(_, argument, _)| argument);
        self.line("at.argument", argument.unwrap_or(NONE));
        let attachment = at.attachment();
        let color = match attachment {
            Some(Attachment::Color(color)) => color,
            _ => NONE,
        };
        let attachment = attachment.map(named);
        self.line("at.attachment", attachment.as_deref().unwrap_or("Other"));
        self.line("at.color", color);
    }

    fn stage(&mut self, stage: &StageModule) {
        self.line("stage", stage.stage.as_raw());
        self.line("entry_point", stage.entry_point.to_str().unwrap());
        self.line("flags", stage.stage_flags.as_raw());
        self.line(
            "required_subgroup_size",
            stage.required_subgroup_size.unwrap_or(0),
        );
        self.line("private_bytes", stage.private_bytes);
        let words: String = stage
            .spirv
            .iter()
            .map(|word| format!("{word:08x}"))
            .collect();
        self.line("words", words);
        for constant in &stage.specialization.constants {
            let (mut axis, mut index, mut of, mut handles) = (NONE, NONE, None, false);
            match constant.key {
                SpecKey::LocalSize(a) | SpecKey::ObjectLocalSize(a) | SpecKey::WorkgroupSize(a) => {
                    axis = a as u32
                }
                SpecKey::TgLength(argument) => index = argument,
                SpecKey::TexelBufferWords { stage, handles: by } => {
                    (of, handles) = (Some(stage), by);
                }
                SpecKey::TextureRows { stage } => of = Some(stage),
                _ => {}
            }
            self.line("constant", constant.id);
            self.line("constant.key", named(constant.key));
            self.line("constant.axis", axis);
            self.line("constant.index", index);
            let of = of.map(named);
            self.line("constant.stage", of.as_deref().unwrap_or("Other"));
            self.flag("constant.handles", handles);
            self.line("constant.size", constant.size);
            self.line("constant.default", constant.default);
        }
        for note in &stage.precision_notes {
            self.line("note", note.code());
        }
        let data = stage.constant_data.as_ref();
        self.line("constant_data_size", data.map_or(0, ConstantData::len));
        let data = data.map(|data| data.at(0x10_0000));
        self.line("constant_data", hex(data.as_deref().unwrap_or(&[])));
        let decided = threadgroup_constants([8, 4, 2]);
        for constant in &stage.specialization.constants {
            if let Some((_, value)) = decided.iter().find(|(key, _)| *key == constant.key) {
                self.line("threadgroup.id", constant.id);
                self.line("threadgroup.value", value);
            }
        }
    }

    fn layout(&mut self, layout: &PipelineLayout) {
        for set in &layout.sets {
            self.line("set", set.set);
            self.line("set.flags", set.flags.as_raw());
            for binding in &set.bindings {
                self.line("binding", binding.binding);
                self.line("binding.type", binding.ty.as_raw());
                self.line("binding.count", binding.count);
                self.line("binding.stages", binding.stages.as_raw());
                self.line("binding.flags", binding.flags.as_raw());
                let (slot, of, index) = match binding.source {
                    BindingSource::Buffer(slot) => (Some(slot), None, NONE),
                    BindingSource::AccelerationStructure { slot, level } => {
                        (Some(slot), Some(named(level)), NONE)
                    }
                    BindingSource::InputAttachment(color) => (None, None, color),
                    _ => (None, None, NONE),
                };
                self.line("binding.source", named(binding.source));
                self.slot_ref("binding.slot", slot);
                self.line("binding.level", of.as_deref().unwrap_or("Other"));
                self.line("binding.index", index);
            }
        }
        for range in &layout.push_constants {
            self.line("range.stages", range.stages.as_raw());
            self.line("range.offset", range.offset);
            self.line("range.size", range.size);
        }
    }

    fn push(&mut self, push: &PushPlacement) {
        self.line("push", named(push.stage));
        let (offset, size) = push.push_range.unwrap_or((0, 0));
        self.line("push.offset", offset);
        self.line("push.size", size);
        self.line("push.block_size", push.argument_table_size);
        self.line("push.tail_word", push.tail_word.unwrap_or(NONE));
        for placed in &push.fields {
            let (in_block, offset) = match placed.loc {
                PushLoc::Push { offset } => (false, offset),
                PushLoc::ArgumentTable { offset } => (true, offset),
                ref other => panic!("{other:?}"),
            };
            self.line("field", named(placed.field));
            self.flag("field.in_block", in_block);
            self.line("field.offset", offset);
            self.line("field.size", placed.size);
            // A slot is written `SlotRef { stage: .., class: .., index: .. }` wherever a field has one.
            let words = format!("{:?}", placed.field);
            let slot = words.split_once("SlotRef { stage: ").map(|(_, slot)| {
                let parts: Vec<_> = slot.split([',', '}']).map(str::trim).collect();
                let class = parts[1].strip_prefix("class: ").unwrap();
                let index = parts[2].strip_prefix("index: ").unwrap();
                format!("{} {class} {index}", parts[0])
            });
            self.line("field.slot", slot.as_deref().unwrap_or("Other Other 0"));
            let (mut index, mut sampled, mut words) = (NONE, "Other".to_owned(), [0; 2]);
            let (mut compares, mut integers) = (false, false);
            match placed.field {
                PushField::VertexBufferStride(of) | PushField::StageInStride(of) => index = of,
                PushField::FetchedColor { color, texels } => {
                    (index, sampled) = (color, named(texels));
                }
                PushField::FetchedPlane { color } => index = color,
                PushField::ConstexprSampler(of) => {
                    match of.sampler {
                        SamplerRef::Constexpr(of) => words = of,
                        SamplerRef::Slot(of) => index = of,
                        ref other => panic!("{other:?}"),
                    }
                    (compares, integers) = (of.compare, of.integer);
                }
                _ => {}
            }
            self.line("field.index", index);
            self.line("field.sampled", sampled);
            self.line("field.sampler", words[0]);
            self.line("field.sampler", words[1]);
            self.flag("field.compares", compares);
            self.flag("field.integers", integers);
        }
    }

    fn slot(&mut self, slot: SlotRef, holds: &SlotInterface) {
        self.slot_ref("slot", Some(slot));
        let other = || "Other".to_owned();
        let (mut form, mut kind, mut sampled) = (other(), other(), other());
        let (mut reads, mut writes, mut alone, mut compares) = (false, false, false, false);
        let (mut window, mut texture) = (None, None);
        match holds {
            SlotInterface::Buffer(of) => {
                (reads, writes) = (of.access.read, of.access.write);
                (form, kind) = (named(of.form), named(of.kind));
                alone = of.attributes_alone;
                if let Window::Bounded { start, len } = of.window {
                    window = Some((start, len));
                }
            }
            SlotInterface::Texture(of) => {
                (reads, writes) = (of.access.read || of.access.sample, of.access.write);
                (sampled, compares) = (named(of.sampled_type), of.depth_compare);
                texture = Some(of);
            }
            SlotInterface::Sampler(of) => compares = of.compare,
            other => panic!("{other:?}"),
        }
        self.flag("slot.reads", reads);
        self.flag("slot.writes", writes);
        self.line("slot.form", form);
        self.line("slot.kind", kind);
        self.flag("slot.attributes_alone", alone);
        self.flag("slot.window_bounded", window.is_some());
        let (start, len) = window.unwrap_or((0, 0));
        self.line("slot.window_start", start);
        self.line("slot.window_size", len);
        self.line(
            "slot.texture_type",
            texture.map_or(0, |of| of.texture_type.as_raw()),
        );
        self.line("slot.sampled", sampled);
        self.flag("slot.samples", texture.is_some_and(|of| of.access.sample));
        self.flag("slot.compares", compares);
        self.flag("slot.storage", texture.is_some_and(|of| of.storage));
        self.flag(
            "slot.declared_format",
            texture.is_some_and(|of| of.declared_format),
        );
        self.flag("slot.rows", texture.is_some_and(|of| of.rows));
    }

    fn compute(&mut self, made: &ComputePipeline) {
        let info = &made.metal_info;
        self.line("max_threads", info.max_total_threads_per_threadgroup);
        self.line(
            "metal_max_threads",
            info.metal_max_total_threads_per_threadgroup,
        );
        self.line("width", info.thread_execution_width);
        self.line("static_memory", info.static_threadgroup_memory_length);
        self.flag("indirect", info.support_indirect_command_buffers);
        self.line("read_only", made.buffers.read_only);
        self.line("written", made.buffers.written);
        self.line("reloaded", made.buffers.reloaded);
        self.flag("loads_pointers", made.buffers.loaded_pointers);
    }

    fn graphics(&mut self, made: &RenderPipeline) {
        let of = &made.graphics;
        self.line("topology", of.topology.as_raw());
        self.line("depth_format", of.depth_format.map_or(0, |of| of.as_raw()));
        self.line(
            "stencil_format",
            of.stencil_format.map_or(0, |of| of.as_raw()),
        );
        self.line("samples", of.rasterization_samples.as_raw());
        self.line("color_outputs", of.color_outputs);
        for state in &of.dynamic_states {
            self.line("dynamic", state.as_raw());
        }
        self.line("blend_color_order", named(of.blend_color_order));
        self.line(
            "max_vertex_amplification_count",
            of.max_vertex_amplification_count,
        );
        self.flag("has_sample_mask", of.sample_mask.is_some());
        self.line("sample_mask", of.sample_mask.unwrap_or(0));
        self.flag("logic_op_enabled", of.logic_op.is_some());
        self.line("logic_op", of.logic_op.map_or(0, |of| of.as_raw()));
        self.flag("alpha_to_coverage", of.alpha_to_coverage);
        self.flag("alpha_to_one", of.alpha_to_one);
        self.flag("rasterizer_discard", of.rasterizer_discard);
        self.flag("declares_layer", of.declares_layer);
        self.flag("vertex_writes_memory", of.vertex_writes_memory);
        self.flag("writes_viewport_index", of.writes_viewport_index);
        self.flag("writes_point_size", of.writes_point_size);
        self.flag("fragment_writes_memory", of.fragment_writes_memory);
        self.flag("reads_barycentric_coord", of.reads_barycentric_coord);
        self.flag("reads_flat_input", of.reads_flat_input);
        self.flag("reads_primitive_id", of.reads_primitive_id);
        self.flag("interpolates_at_sample", of.interpolates_at_sample);
        let patches = of.tessellation.as_ref();
        self.flag("tessellates", patches.is_some());
        let domain = patches.map(|of| named(of.domain));
        self.line("patch_domain", domain.as_deref().unwrap_or("Other"));
        let number = |of: Option<u32>| of.unwrap_or(0);
        self.line(
            "patch_control_points",
            number(patches.map(|of| of.patch_control_points)),
        );
        self.line(
            "control_points",
            number(patches.map(|of| of.control_points)),
        );
        self.line(
            "factor_step_function",
            number(patches.map(|of| of.factor_step_function.as_raw())),
        );
        self.line(
            "control_point_index_type",
            number(patches.map(|of| of.control_point_index_type.as_raw())),
        );
        self.line(
            "tessellation_push_offset",
            number(patches.map(|of| of.push_offset)),
        );
        let blends = of.color_blend_attachments();
        for (attachment, (mask, blend)) in of.color_attachments.iter().zip(blends) {
            self.line("color", attachment.map_or(0, |of| of.format.as_raw()));
            self.line("color.write_mask", mask.as_raw());
            self.flag("color.blend", blend.is_some());
            let of = |value: fn(&BlendState) -> i32| blend.as_ref().map_or(0, value);
            self.line("color.src_color", of(|of| of.src_color.as_raw()));
            self.line("color.dst_color", of(|of| of.dst_color.as_raw()));
            self.line("color.color_op", of(|of| of.color_op.as_raw()));
            self.line("color.src_alpha", of(|of| of.src_alpha.as_raw()));
            self.line("color.dst_alpha", of(|of| of.dst_alpha.as_raw()));
            self.line("color.alpha_op", of(|of| of.alpha_op.as_raw()));
        }
        let stride = |stride: VertexStride| match stride {
            VertexStride::Static(stride) => stride,
            VertexStride::PerBind => NONE,
        };
        for of in &made.vertex_input.bindings {
            self.line("vertex_binding", of.binding);
            self.line("vertex_binding.buffer_index", of.buffer_index);
            self.line("vertex_binding.stride", stride(of.stride));
            self.line("vertex_binding.input_rate", of.input_rate.as_raw());
            self.line("vertex_binding.divisor", of.divisor);
        }
        for of in &made.vertex_input.attributes {
            self.line("vertex_attribute", of.location);
            self.line("vertex_attribute.binding", of.binding);
            self.line("vertex_attribute.format", of.format.as_raw());
            self.line("vertex_attribute.offset", of.offset);
        }
        for of in &made.vertex_input.pulled {
            self.line("pulled", of.attribute);
            self.line("pulled.buffer_index", of.buffer_index);
            self.line("pulled.format", of.format.as_raw());
            self.line("pulled.offset", of.offset);
            self.line("pulled.stride", stride(of.stride));
            self.line("pulled.step_function", of.step_function.as_raw());
            self.line("pulled.step_rate", of.step_rate);
        }
    }

    /// What both kinds of pipeline say; `own` prints what one says alone.
    fn pipeline<P: PipelineArtifact>(
        &mut self,
        device: &Device,
        made: &P,
        (kind, stages, layout, interface, dependencies): (
            u32,
            &[StageModule],
            &PipelineLayout,
            &PipelineInterface,
            &[RuntimeDependency],
        ),
        own: impl FnOnce(&mut Dump),
    ) {
        self.line("kind", kind);
        let key = *made.key().digest();
        self.line("key", hex(&key));
        for stage in stages {
            self.stage(stage);
        }
        self.layout(layout);
        for push in &interface.push {
            self.push(push);
        }
        for (slot, holds) in &interface.slots {
            self.slot(*slot, holds);
        }
        for dependency in dependencies {
            self.line("dependency", named(dependency.fact));
        }
        self.flag("writes_memory", interface.writes_memory);
        self.flag("reaches_unbound", interface.reaches_unbound_handles);
        self.flag("reads_unbound", interface.reads_unbound_resources);
        self.flag("writes_unbound", interface.writes_unbound_resources);
        self.flag("writes_unbound_textures", interface.writes_unbound_textures);
        self.flag(
            "unbound_storage_textures",
            interface.unbound_storage_textures,
        );
        self.flag("reaches_command_buffers", interface.reaches_command_buffers);
        self.flag("handle_float_images", interface.handle_float_images);
        self.flag("handle_float_writes", interface.handle_float_writes);
        self.flag("handle_texel_reads", interface.handle_texel_reads);
        self.flag("handle_samplers", interface.handle_samplers);
        own(self);
        let bytes = made.to_bytes();
        self.line("artifact", hex(&bytes));
        let again = P::from_bytes_for_key(&bytes, &PipelineKey::new(key), device).unwrap();
        self.line("again", hex(again.key().digest()));
        let mut other = key;
        other[0] ^= 1;
        let refused = P::from_bytes_for_key(&bytes, &PipelineKey::new(other), device).err();
        let refused = refused.expect("an artifact of another key");
        self.line("error", "InvalidArtifact");
        self.line("error.kind", named(refused));
        self.line(
            "error.message",
            format!("the stored pipeline cannot be used here, translate it again: {refused}"),
        );
        self.line("error.feature", "Other");
        self.line("error.basis", "Other");
        self.line("error.cause", "");
        self.line("error.symbol", "");
        self.flag("error.retry", false);
    }

    fn kernel(&mut self, device: &Device, library: &Library, index: u32, specialized: bool) {
        let function = library.function_at(index).unwrap();
        self.line("kernel", function.info().name);
        self.flag("specialized", specialized);
        let mut constants = FunctionConstantValues::defaults();
        if specialized {
            for constant in function.info().constants {
                let size = match constant.ty {
                    Some(DataType::Bool) => 1,
                    Some(DataType::Short | DataType::UShort | DataType::Half) => 2,
                    Some(DataType::Int | DataType::UInt | DataType::Float) => 4,
                    _ => continue,
                };
                let value = FunctionConstantValue::new(constant.ty.unwrap(), vec![0; size]);
                constants.by_name.insert(constant.name.to_string(), value);
            }
        }
        let mut kernel = FunctionDescriptor::new(function);
        if specialized {
            (kernel.constants, kernel.specialized) = (constants, true);
        }
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(kernel));
        let asked = device.compute_pipeline_key(&descriptor);
        self.line("asked", hex(asked.digest()));
        match device.compile_compute_pipeline(&descriptor, &Budget::standard()) {
            Ok(made) => {
                let stages = std::slice::from_ref(&made.stage);
                let all = (
                    1,
                    stages,
                    &made.layout,
                    &made.interface,
                    &*made.dependencies,
                );
                self.pipeline(device, &made, all, |dump| dump.compute(&made));
            }
            Err(error) => self.error(&error),
        }
    }

    fn render(&mut self, device: &Device, library: &Library, index: u32, fragment: Option<u32>) {
        let stage = |index| {
            let function = FunctionDescriptor::new(library.function_at(index).unwrap());
            StageSource::Function(function)
        };
        let name = |index| library.function_at(index).unwrap().info().name.to_owned();
        self.line("vertex", name(index));
        let mut descriptor = RenderPipelineDescriptor::new(stage(index));
        if let Some(fragment) = fragment {
            self.line("fragment", name(fragment));
            descriptor.fragment = Some(stage(fragment));
            let mut color = ColorAttachmentDescriptor::new(PixelFormat::BGRA8Unorm);
            color.blending_enabled = true;
            color.source_rgb_blend_factor = BlendFactor::SourceAlpha;
            color.destination_rgb_blend_factor = BlendFactor::OneMinusSourceAlpha;
            color.write_mask = ColorWriteMask::RED | ColorWriteMask::ALPHA;
            descriptor.color_attachments[0] = Some(color);
            descriptor.depth_format = Some(PixelFormat::Depth32Float);
            descriptor.raster_sample_count = 4;
        } else {
            descriptor.rasterization_enabled = false;
        }
        let mut vertex = VertexDescriptor::new();
        for index in 0..8 {
            let attribute = VertexAttributeDescriptor::new(VertexFormat::Float4, 16 * index, 10);
            vertex.attributes.insert(index, attribute);
        }
        let layout = VertexBufferLayoutDescriptor::new(Some(128));
        vertex.layouts.insert(10, layout);
        descriptor.vertex_descriptor = Some(vertex);
        let budget = Budget::standard();
        if let Ok(asked) = device.render_pipeline_key(&descriptor, &budget) {
            self.line("asked", hex(asked.pipeline.digest()));
        }
        match device.compile_render_pipeline(&descriptor, &budget) {
            Ok(made) => {
                let all = (
                    2,
                    &*made.stages,
                    &made.layout,
                    &made.interface,
                    &*made.dependencies,
                );
                self.pipeline(device, &made, all, |dump| dump.graphics(&made));
            }
            Err(error) => self.error(&error),
        }
    }

    fn library(&mut self, device: &Device, path: &Path) {
        self.0 += "library\n";
        let library = match Library::parse(&std::fs::read(path).unwrap()) {
            Ok(library) => library,
            Err(error) => return self.error(&error),
        };
        self.line("type", named(library.library_type()));
        let fragment = (library.functions()).position(|info| info.stage == FunctionStage::Fragment);
        for (index, info) in library.functions().enumerate() {
            self.line("function", info.name);
            self.line("function.stage", named(info.stage));
            self.line("function.air_hash", hex(&info.air_hash));
            for constant in info.constants {
                self.line("function.constant", &constant.name);
                self.line("function.constant.index", constant.index.unwrap_or(NONE));
                self.line(
                    "function.constant.type",
                    constant.ty.map_or(0, DataType::as_raw),
                );
            }
            if info.stage == FunctionStage::Kernel {
                self.kernel(device, &library, index as u32, false);
                if !info.constants.is_empty() {
                    self.kernel(device, &library, index as u32, true);
                }
            } else if info.stage == FunctionStage::Vertex {
                let fragment = fragment.map(|index| index as u32);
                self.render(device, &library, index as u32, fragment);
            }
        }
    }
}

/// Vulkan's name of the extension Rust calls `name`: `ExtMeshShader` is `VK_EXT_mesh_shader`, and a
/// number begins no word (`VK_KHR_maintenance5`).
fn vulkan_name(name: &str) -> String {
    let (vendors, mut rest) = (["Ext", "Khr", "Nv", "Amd", "Intel", "Arm", "Valve"], name);
    let mut out = "VK_".to_owned();
    for vendor in vendors {
        if let Some(of) = name.strip_prefix(vendor) {
            (out, rest) = (format!("VK_{}", vendor.to_uppercase()), of);
            break;
        }
    }
    for c in rest.chars() {
        if c.is_ascii_uppercase() {
            out.push('_');
        }
        out.push(c.to_ascii_lowercase());
    }
    out
}

/// The whole of it for a device's profile and libraries.
pub fn dump(profile: &Path, libraries: &[std::path::PathBuf]) -> String {
    let mut dump = Dump::default();
    let version: Vec<u32> = (env!("CARGO_PKG_VERSION").split('.'))
        .map(|part| part.parse().unwrap())
        .collect();
    let version = (version[0] << 22) | (version[1] << 12) | version[2];
    dump.line("version", version);
    dump.line("semantics", cache::SEMANTICS_VERSION);
    dump.line("artifact_format", cache::ARTIFACT_FORMAT_VERSION);
    let device = dump.device(profile);
    for library in libraries {
        dump.library(&device, library);
    }
    dump.0
}
