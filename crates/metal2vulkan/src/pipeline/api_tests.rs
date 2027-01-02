//! Unit tests of the public API types: constructors and serde round trips under the `serde`
//! feature. `Send + Sync`, `#[non_exhaustive]`, and the frozen names are pinned from outside the
//! crate by `tests/api_surface.rs`.

use std::sync::Arc;

use super::*;
use crate::cache::{PipelineKey, VariantKey};
use crate::{metal, vk};

#[test]
fn keys_and_inputs_start_empty() {
    assert!(VariantKey::new().is_empty());
    let mut v = VariantKey::new();
    v.emulated_simdgroups = true;
    assert!(!v.is_empty());
    assert_eq!(LoweringInputs::new(), LoweringInputs::default());
    let key = PipelineKey::new([0xab; 32]);
    assert_eq!(key.digest(), &[0xab; 32]);
    assert!(format!("{key:?}").starts_with("PipelineKey(abab"));
}

#[test]
fn stage_module_bytes_are_little_endian_words() {
    let m = StageModule {
        stage: vk::ShaderStage::COMPUTE,
        entry_point: c"main",
        spirv: Arc::from(vec![0x0723_0203u32, 0x0001_0500]),
        specialization: SpecializationLayout::default(),
        required_subgroup_size: None,
        stage_flags: vk::PipelineShaderStageCreateFlags::empty(),
        precision_notes: Vec::new(),
        strategies: StrategyCensus::default(),
        rounded_colors: Vec::new(),
        own_pixel_textures: Vec::new(),
        in_place_colors: Vec::new(),
        in_place_textures: Vec::new(),
        private_bytes: 0,
        constant_data: None,
        stats: ModuleStats::default(),
    };
    assert_eq!(
        m.spirv_bytes(),
        [0x03, 0x02, 0x23, 0x07, 0x00, 0x05, 0x01, 0x00]
    );
}

/// One populated value of each serde-enabled pipeline and cache type.
#[cfg(feature = "serde")]
mod serde_round_trips {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};

    use crate::cache::ArtifactError;
    use crate::pipeline::facts::RuntimeFact;
    use crate::pipeline::sym::{SampledType, SlotClass, SlotRef, SpecKey, Stage};

    fn slot(stage: Stage, class: SlotClass, index: u32) -> SlotRef {
        SlotRef {
            stage,
            class,
            index,
        }
    }

    fn round_trip<T>(value: &T)
    where
        T: serde::Serialize + serde::de::DeserializeOwned + PartialEq + std::fmt::Debug,
    {
        let json = serde_json::to_string(value).expect("serializes");
        let back: T = serde_json::from_str(&json).expect("deserializes");
        assert_eq!(&back, value, "{json}");
    }

    fn buffer(index: u32) -> SlotRef {
        slot(Stage::Fragment, SlotClass::Buffer, index)
    }

    #[test]
    fn cache_keys() {
        round_trip(&PipelineKey::new([7; 32]));
        let mut storage_images = BTreeMap::new();
        storage_images.insert(
            slot(Stage::Kernel, SlotClass::Texture, 2),
            StorageImageChoice {
                vk_format: vk::Format::R8G8B8A8_UNORM,
                class: StorageImageClass::SwizzleBgra,
                alias: Some(AliasView::new(vk::Format::B8G8R8A8_UNORM)),
                numeric: None,
                x_channel: false,
            },
        );
        let mut formatless =
            StorageImageChoice::new(vk::Format::UNDEFINED, StorageImageClass::Identity);
        formatless.numeric = Some(SampledType::Sint);
        storage_images.insert(slot(Stage::Kernel, SlotClass::Texture, 3), formatless);
        round_trip(&VariantKey {
            storage_images,
            emulated_simdgroups: true,
            partial_threadgroups: true,
            extended_range: BTreeMap::from([(
                slot(Stage::Kernel, SlotClass::Texture, 5),
                crate::metal::format::ExtendedRange::Bgra10 { srgb: true },
            )]),
            region_viewports: true,
            depth_range_fold: true,
            viewport_fold: true,
            indirect_records: true,
            pulled_attributes: true,
            input_attachments: 8,
            tile_image_attachments: true,
            texel_swizzles: true,
        });
        round_trip(&ArtifactError::WrongDevice);
    }

    #[test]
    fn lower_inputs() {
        let mut attributes = BTreeMap::new();
        attributes.insert(0, VertexFetch::FixedFunction);
        attributes.insert(
            1,
            VertexFetch::Pulled {
                format: metal::VertexFormat::UChar3,
                buffer_index: 29,
                offset: 12,
                step_function: metal::VertexStepFunction::PerInstance,
                step_rate: 2,
                stride: Some(32),
            },
        );
        round_trip(&LoweringInputs {
            vertex_fetch: Some(VertexFetchProjection { attributes }),
            storage_images: BTreeMap::new(),
            texel_swizzles: true,
            storage_swizzles: BTreeMap::from([(
                slot(Stage::Kernel, SlotClass::Texture, 2),
                metal::TextureSwizzleChannels::DEFAULT,
            )]),
            emulated_simdgroups: true,
            stage_input: Some({
                let mut d = StageInputDescriptor::new();
                d.attributes.insert(
                    3,
                    StageInputAttributeDescriptor::new(metal::AttributeFormat::Half2, 8, 5),
                );
                let mut l = StageInputLayoutDescriptor::new(Some(12));
                l.step_function = metal::StepFunction::ThreadPositionInGridYIndexed;
                d.layouts.insert(5, l);
                d.index_type = metal::IndexType::UInt32;
                d.index_buffer_index = 6;
                d
            }),
            signed_color_attachments: BTreeSet::from([0, 6]),
            tile_attachments: Some(BTreeMap::from([
                (0, metal::PixelFormat::RGBA16Float),
                (3, metal::PixelFormat::R32Uint),
            ])),
            multisampled: true,
            viewport_index_varying: true,
            max_call_stack_depth: Some(8),
            open_cl_mode: true,
            render_target_array_index_varying: true,
            primitive_id_varying: true,
            indirect_range: true,
            alias_handles: true,
            command_strides: BTreeSet::from([0, 30]),
            held_colors: BTreeMap::from([
                (
                    0,
                    HeldColor {
                        rules: [
                            Some(ChannelWrite::Srgb),
                            Some(ChannelWrite::Srgb),
                            Some(ChannelWrite::Srgb),
                            Some(ChannelWrite::Device),
                        ],
                        ..HeldColor::default()
                    },
                ),
                (
                    2,
                    HeldColor {
                        rules: [
                            Some(ChannelWrite::FloatTowardZero {
                                mantissa: 10,
                                signed: true,
                            }),
                            None,
                            None,
                            None,
                        ],
                        ..HeldColor::default()
                    },
                ),
                (
                    3,
                    HeldColor {
                        form: ColorForm::Raw(ExtendedRangeColor::new(
                            crate::metal::format::ExtendedRange::Bgra10 { srgb: true },
                            true,
                        )),
                        ..HeldColor::default()
                    },
                ),
                (
                    4,
                    HeldColor {
                        rules: [Some(ChannelWrite::Snorm {
                            bits: 16,
                            blended: true,
                        }); 4],
                        form: ColorForm::Rotated {
                            alpha_in_red: true,
                            inexact: true,
                        },
                        factors: Some([
                            crate::pipeline::FactorLane::One,
                            crate::pipeline::FactorLane::Output(3),
                            crate::pipeline::FactorLane::Output(3),
                            crate::pipeline::FactorLane::Zero,
                        ]),
                        blend: Some(crate::pipeline::FunctionBlend {
                            equation: ExtendedUnormBlend::of(
                                &crate::pipeline::ColorAttachmentDescriptor::new(
                                    metal::PixelFormat::ARGB8Unorm,
                                ),
                            ),
                            normalized: true,
                        }),
                    },
                ),
                (
                    5,
                    HeldColor {
                        form: ColorForm::Word(
                            crate::metal::format::WordAttachment::layout(
                                metal::PixelFormat::ABGR4Unorm,
                            )
                            .expect("a word layout"),
                        ),
                        ..HeldColor::default()
                    },
                ),
                (
                    6,
                    HeldColor {
                        form: ColorForm::Unorm(
                            ExtendedUnormColor::new(metal::PixelFormat::BGRA10XR).with_blend(
                                ExtendedUnormBlend::of(
                                    &crate::pipeline::ColorAttachmentDescriptor::new(
                                        metal::PixelFormat::BGRA10XR,
                                    ),
                                ),
                            ),
                        ),
                        ..HeldColor::default()
                    },
                ),
            ]),
            primitive_varyings: BTreeSet::from([
                VaryingKey::user(b"weight"),
                VaryingKey::viewport_index(),
            ]),
            absent_varyings: BTreeSet::from([VaryingKey::user(b"generated(5colorDv4_f)")]),
            partial_threadgroups: true,
            extended_range: BTreeMap::from([(
                slot(Stage::Fragment, SlotClass::Texture, 2),
                crate::metal::format::ExtendedRange::Bgr10 { srgb: false },
            )]),
            unattached_colors: BTreeSet::from([5, 7]),
            stencil_color: Some(4),
            sample_mask: Some([0b1010, 0b0010, 0b1000, 0]),
            alpha_test: Some(metal::CompareFunction::GreaterEqual),
            depth_compare_clamp_mask: 0x8000_0005,
            opaque_color: true,
            threadgroup_size_matches_tile_size: true,
            texture_write_rounding: metal::TextureWriteRoundingMode::NearestEven,
            uniform_varyings: BTreeSet::from([VaryingKey::user(b"user(tint)")]),
            widened_varyings: BTreeMap::from([(VaryingKey::user(b"user(tint)"), 4)]),
            instanced_attributes: BTreeSet::from([1]),
            object_payload: Some(64),
            unread_primitive_id: true,
            region_viewports: true,
            depth_range_fold: true,
            viewport_fold: true,
            indirect_records: true,
            mesh_records: true,
            push_base: 24,
            word_bound_buffers: BTreeSet::from([slot(Stage::Kernel, SlotClass::Buffer, 2)]),
            stated_alignments: true,
            uniform_constant_buffers: true,
            storage_constant_buffers: BTreeSet::from([slot(Stage::Kernel, SlotClass::Buffer, 3)]),
            arrayed_fetches: BTreeSet::from([1]),
            volume_fetches: BTreeSet::from([2]),
            chroma_pairs: BTreeSet::from([slot(Stage::Fragment, SlotClass::Texture, 2)]),
            chroma_handles: true,
            two_plane_slots: BTreeSet::from([slot(Stage::Fragment, SlotClass::Texture, 3)]),
            two_plane_handles: true,
            two_plane_srgb: true,
            xr_srgb_slots: BTreeSet::from([slot(Stage::Fragment, SlotClass::Texture, 4)]),
            xr_srgb_state: crate::pipeline::XrSrgbState {
                channels: true,
                one_level: false,
                samplers: crate::pipeline::XrSrgbSamplers::Common,
            },
            xr_srgb_handles: true,
            padded_handles: true,
            no_extended_slots: true,
            no_extended_handles: true,
            extended_borders: true,
            input_attachments: BTreeMap::from([(0, SampledType::Float), (2, SampledType::Uint)]),
            tile_image_attachments: true,
            texture_rows: true,
            placed_samples: true,
        });
    }

    #[test]
    fn layout_and_vertex_input() {
        let layout = PipelineLayout {
            sets: vec![DescriptorSetLayout {
                set: 0,
                bindings: vec![
                    DescriptorBinding {
                        binding: 0,
                        ty: vk::DescriptorType::STORAGE_BUFFER,
                        count: 1,
                        stages: vk::ShaderStageFlags::FRAGMENT,
                        source: BindingSource::Buffer(buffer(0)),
                        flags: vk::DescriptorBindingFlags::empty(),
                    },
                    DescriptorBinding {
                        binding: 1,
                        ty: vk::DescriptorType::STORAGE_BUFFER,
                        count: 1,
                        stages: vk::ShaderStageFlags::FRAGMENT,
                        source: BindingSource::Buffer(buffer(1)),
                        flags: vk::DescriptorBindingFlags::empty(),
                    },
                ],
                flags: vk::DescriptorSetLayoutCreateFlags::empty(),
            }],
            push_constants: vec![PushConstantRange {
                stages: vk::ShaderStageFlags::FRAGMENT,
                offset: 64,
                size: 16,
            }],
        };
        round_trip(&layout);
        round_trip(&VertexInputState {
            bindings: vec![VertexBinding {
                binding: 0,
                buffer_index: 30,
                input_rate: vk::VertexInputRate::VERTEX,
                divisor: 1,
                stride: VertexStride::PerBind,
            }],
            attributes: vec![VertexAttribute {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32B32_SFLOAT,
                offset: 0,
            }],
            pulled: vec![PulledAttribute {
                attribute: 1,
                buffer_index: 29,
                format: metal::VertexFormat::UChar3,
                offset: 12,
                step_function: metal::VertexStepFunction::PerInstance,
                step_rate: 2,
                stride: VertexStride::Static(20),
            }],
        });
    }

    #[test]
    fn graphics_interface_and_artifact_facts() {
        round_trip(&GraphicsState {
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            color_attachments: vec![
                Some(ColorAttachmentState {
                    format: vk::Format::B8G8R8A8_UNORM,
                    write_mask: vk::ColorComponentFlags::R,
                    blend: Some(BlendState {
                        src_color: vk::BlendFactor::SRC_ALPHA,
                        dst_color: vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
                        color_op: vk::BlendOp::ADD,
                        src_alpha: vk::BlendFactor::ONE,
                        dst_alpha: vk::BlendFactor::ZERO,
                        alpha_op: vk::BlendOp::ADD,
                    }),
                }),
                None,
            ],
            depth_format: Some(vk::Format::D32_SFLOAT),
            stencil_format: None,
            rasterization_samples: vk::SampleCountFlags::COUNT_4,
            alpha_to_coverage: true,
            alpha_to_one: false,
            blend_color_order: BlendColorOrder::Rotated,
            rasterizer_discard: false,
            dynamic_states: vec![vk::DynamicState::VIEWPORT],
            max_vertex_amplification_count: 2,
            declares_layer: true,
            tessellation: Some(TessellationState {
                patch_control_points: 1,
                domain: PatchDomain::Quad,
                control_points: 16,
                factor_step_function: metal::TessellationFactorStepFunction::PerPatchAndPerInstance,
                push_offset: 20,
                control_point_index_type: metal::TessellationControlPointIndexType::UInt16,
            }),
            vertex_writes_memory: true,
            writes_viewport_index: true,
            writes_point_size: true,
            reads_barycentric_coord: true,
            reads_flat_input: true,
            reads_primitive_id: true,
            interpolates_at_sample: true,
            fragment_writes_memory: true,
            color_outputs: 0b101,
            sample_mask: Some(0b1001),
            logic_op: Some(vk::LogicOp::EQUIVALENT),
            max_total_threads_per_object_threadgroup: Some(64),
            max_total_threads_per_mesh_threadgroup: Some(1024),
        });
        let mut slots = BTreeMap::new();
        slots.insert(
            buffer(0),
            SlotInterface::Buffer(BufferSlot {
                access: AccessSet::READ_WRITE,
                window: Window::Bounded { start: -8, len: 24 },
                form: BufferForm::Descriptor,
                kind: BufferKind::VisibleFunctionTable,
                attributes_alone: true,
            }),
        );
        slots.insert(
            slot(Stage::Fragment, SlotClass::Texture, 1),
            SlotInterface::Texture(TextureSlot {
                texture_type: metal::TextureType::Type2DArray,
                sampled_type: SampledType::Uint,
                depth_compare: false,
                access: TextureAccess::new(false, true, true),
                storage: true,
                declared_format: false,
                rows: true,
            }),
        );
        slots.insert(
            slot(Stage::Fragment, SlotClass::Sampler, 0),
            SlotInterface::Sampler(SamplerSlot { compare: true }),
        );
        round_trip(&PipelineInterface {
            slots,
            push: Vec::new(),
            reaches_command_buffers: true,
            reads_unbound_resources: true,
            unbound_reading_stages: vec![Stage::Fragment],
            writes_unbound_resources: false,
            unbound_storage_textures: false,
            writes_unbound_textures: false,
            reaches_unbound_handles: false,
            writes_memory: true,
            numbered_samplers: vec![
                (
                    Stage::Fragment,
                    vec![NumberedSampler::Constexpr([7, 0]), NumberedSampler::Read],
                ),
                (Stage::Vertex, vec![NumberedSampler::Write]),
            ],
            stage_in: vec![crate::pipeline::stage_io::StageInFetch {
                format: metal::AttributeFormat::Float2,
                buffer_index: 3,
                offset: 8,
                stride: None,
                step_function: metal::StepFunction::ThreadPositionInGridY,
                step_rate: 2,
                index: None,
            }],
            handle_float_images: true,
            handle_float_writes: true,
            handle_texel_reads: true,
            handle_samplers: true,
        });
        round_trip(&RuntimeDependency {
            fact: RuntimeFact::StorageTextureNumericType {
                slot: slot(Stage::Kernel, SlotClass::Texture, 0),
            },
        });
        round_trip(&SpecializationLayout {
            constants: vec![SpecConstant {
                id: 0,
                key: SpecKey::TgLength(1),
                size: 4,
                default: 0,
            }],
        });
        round_trip(&ComputePipelineMetalInfo {
            max_total_threads_per_threadgroup: 1024,
            thread_execution_width: 32,
            static_threadgroup_memory_length: 4096,
            support_indirect_command_buffers: true,
            metal_max_total_threads_per_threadgroup: 960,
        });
        let mut census = StrategyCensus::default();
        census.entries.insert(
            "Access::SsboWord".into(),
            StrategyUse { uses: 3, words: 90 },
        );
        round_trip(&census);
        round_trip(&PrecisionNote::GradFromBias);
    }

    /// An interface that does not state whether its functions reach a resource beyond their bound
    /// slots, or write a texture so, does it: each field reads `true` where it is missing, for a
    /// pipeline's interface and a function's.
    #[test]
    fn an_interface_without_its_reach_fact_reaches_beyond_its_slots() {
        let mut stated = serde_json::to_value(PipelineInterface::default()).expect("serializes");
        let fields = stated.as_object_mut().expect("an object");
        for fact in ["reaches_unbound_handles", "writes_unbound_textures"] {
            assert_eq!(
                fields.remove(fact),
                Some(serde_json::Value::Bool(false)),
                "{fact}"
            );
        }
        let read: PipelineInterface = serde_json::from_value(stated).expect("deserializes");
        assert!(read.reaches_unbound_handles && read.writes_unbound_textures);
    }

    /// Slot-keyed maps are pair sequences; a repeated key is rejected so the encoding stays
    /// canonical.
    #[test]
    fn slot_keyed_maps_reject_duplicate_keys() {
        let pair = serde_json::to_string(&buffer(1)).expect("serializes");
        let choice = serde_json::to_string(&StorageImageChoice::new(
            vk::Format::R32_UINT,
            StorageImageClass::Identity,
        ))
        .expect("serializes");
        let once = format!(r#"{{"storage_images":[[{pair},{choice}]]}}"#);
        assert!(serde_json::from_str::<VariantKey>(&once).is_ok());
        let twice = format!(r#"{{"storage_images":[[{pair},{choice}],[{pair},{choice}]]}}"#);
        let err = serde_json::from_str::<VariantKey>(&twice).unwrap_err();
        assert!(err.to_string().contains("duplicate map key"), "{err}");
    }
}

#[test]
fn descriptor_constructors_use_metal_defaults() {
    let attachment = ColorAttachmentDescriptor::new(metal::PixelFormat::BGRA8Unorm);
    assert!(!attachment.blending_enabled);
    assert_eq!(attachment.source_rgb_blend_factor, metal::BlendFactor::One);
    assert_eq!(
        attachment.destination_alpha_blend_factor,
        metal::BlendFactor::Zero
    );
    assert_eq!(attachment.write_mask, metal::ColorWriteMask::ALL);
    let layout = VertexBufferLayoutDescriptor::new(Some(16));
    assert_eq!(layout.step_function, metal::VertexStepFunction::PerVertex);
    assert_eq!(layout.step_rate, 1);
    let tess = TessellationDescriptor::default();
    assert_eq!(tess.max_tessellation_factor, 16);
    assert_eq!(tess.partition_mode, metal::TessellationPartitionMode::Pow2);
    let values = crate::library::FunctionConstantValues::defaults();
    assert!(values.is_empty());
    let values = values.with_index(
        2,
        crate::library::FunctionConstantValue::new(metal::DataType::Bool, vec![1]),
    );
    assert!(!values.is_empty());
    let key = crate::library::FunctionCompileKey::new([1; 32]);
    assert_eq!(key.digest(), &[1; 32]);
    assert!(format!("{key:?}").starts_with("FunctionCompileKey(0101"));
}

#[cfg(feature = "serde")]
#[test]
fn descriptor_and_library_serde_round_trips() {
    use crate::library::{
        FunctionCompileKey, FunctionConstant, FunctionConstantValue, FunctionConstantValues,
    };

    fn round_trip<T>(value: &T)
    where
        T: serde::Serialize + serde::de::DeserializeOwned + PartialEq + std::fmt::Debug,
    {
        let json = serde_json::to_string(value).expect("serializes");
        let back: T = serde_json::from_str(&json).expect("deserializes");
        assert_eq!(&back, value, "{json}");
    }

    let mut attachment = ColorAttachmentDescriptor::new(metal::PixelFormat::RGBA8Unorm);
    attachment.blending_enabled = true;
    attachment.write_mask = metal::ColorWriteMask::RED;
    round_trip(&attachment);
    let mut vd = VertexDescriptor::new();
    vd.layouts
        .insert(30, VertexBufferLayoutDescriptor::new(None));
    vd.attributes.insert(
        0,
        VertexAttributeDescriptor::new(metal::VertexFormat::Float3, 0, 30),
    );
    round_trip(&vd);
    let mut si = StageInputDescriptor::new();
    si.layouts
        .insert(0, StageInputLayoutDescriptor::new(Some(16)));
    si.attributes.insert(
        1,
        StageInputAttributeDescriptor::new(metal::AttributeFormat::Float4, 0, 0),
    );
    round_trip(&si);
    round_trip(&TessellationDescriptor::default());
    round_trip(
        &FunctionConstantValues::defaults()
            .with_index(
                0,
                FunctionConstantValue::new(metal::DataType::Int, vec![7, 0, 0, 0]),
            )
            .with_name(
                "scale",
                FunctionConstantValue::new(metal::DataType::Float, vec![0; 4]),
            ),
    );
    round_trip(&FunctionConstant {
        name: "use_fog".into(),
        index: Some(3),
        ty: Some(metal::DataType::Bool),
    });
    round_trip(&FunctionCompileKey::new([9; 32]));
}

/// Every precision note's code is `metal2vulkan-degrade-` and the note's name in kebab case, and
/// no two notes share one. The names are read from the enum's source, each note made from its
/// name through serde, so a note added to the enum is checked with no list to extend.
#[cfg(feature = "serde")]
#[test]
fn every_precision_note_code_is_its_name_in_kebab_case() {
    let source = include_str!("artifact.rs");
    let start = source.find("pub enum PrecisionNote {").expect("the enum");
    let body = &source[start..];
    let body = &body[..body.find("\n}\n").expect("the enum's end")];
    let mut codes = std::collections::BTreeSet::new();
    for line in body.lines().skip(1) {
        let Some(name) = line.strip_prefix("    ").and_then(|l| l.strip_suffix(',')) else {
            continue;
        };
        if !name.starts_with(|c: char| c.is_ascii_uppercase())
            || !name.chars().all(|c| c.is_ascii_alphanumeric())
        {
            continue;
        }
        let note: PrecisionNote =
            serde_json::from_str(&format!("\"{name}\"")).expect("a variant's name");
        let mut kebab = String::new();
        let mut after_lower = false;
        for c in name.chars() {
            if c.is_ascii_uppercase() && after_lower {
                kebab.push('-');
            }
            after_lower = c.is_ascii_lowercase() || c.is_ascii_digit();
            kebab.push(c.to_ascii_lowercase());
        }
        assert_eq!(
            note.code(),
            format!("metal2vulkan-degrade-{kebab}"),
            "{name}"
        );
        assert!(codes.insert(note.code()), "{name}: a code another note has");
    }
    assert!(!codes.is_empty(), "no variant read from the enum's source");
}
