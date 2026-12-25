//! `mesh-resources`: what an object function and a mesh function read of the resources an encoder
//! binds at their own slots: `setObjectBuffer:`, `setObjectBufferOffset:`, `setObjectBytes:`,
//! `setObjectTexture:`, `setObjectSamplerState:` with and without LOD clamps, and the mesh stage's
//! twins.
//!
//! The owned fixture `mesh_resources`: both functions read the same six things into four words, the
//! object function's over the left half of a 4 by 4 `RGBA32Uint` target and the mesh function's over
//! the right. Every word names what was read and by whom, so a slot of one stage read in the other,
//! or an offset or a clamp lost, shows as the word it gave:
//!
//! | word | what it is |
//! |---|---|
//! | 0 | buffer 0's first word past its offset |
//! | 1 | the inline bytes of buffer 1 |
//! | 2 | texel (1, 2) of texture 0 |
//! | 3 | the levels texture 1 read at: level 3 through sampler 0, levels 0 and 9 through sampler 1, a byte each |
//!
//! Two rows, each a pass of its own: `bound` binds the buffers at offset 0 and one sampler state
//! plainly at both slots; `moved` moves each buffer's offset after binding it, and binds the state
//! at slot 1 with clamps, the object stage's 1 to 2 and the mesh stage's 0 to 1.
//!
//! `mesh-resource-ranges` binds the same things by the setters that take a range of slots:
//! `setObjectBuffers:offsets:withRange:`, `setObjectTextures:withRange:`,
//! `setObjectSamplerStates:withRange:` with and without LOD clamps, and the mesh stage's twins.
//! Its `bound` binds slots 0 and 1 in one call a kind; its `moved` first binds slots 0 and 1 the
//! wrong way round, then slot 0 and slot 1 each by a range of one from its own place, the buffer
//! at its moved offset, and clamps both samplers in one call, slot 0's to every level. So both of
//! its rows answer `mesh-resources`' own words, and a range that lost its first slot, an offset or
//! a clamp answers others.
//!
//! Nothing here can fault a GPU: two passes of one draw, every texture read-only and every read
//! inside its resource, no loop in the fixture.

use crate::allowance::Allowance;
use crate::case::{
    call, made, Abort, Case, Handle, Input, MeshFunctions, MeshSlots, MeshStage, MeshStep,
    MetalSource, SamplerSpec, Side, TARGET_TEXEL,
};
use crate::degradation::Degradation;
use crate::recording::ShaderRef;
use crate::render::LodClamp;
use crate::texture::{TextureRequest, Upload};
use crate::transcript::{Aspect, ByteLayout, Element, Gaps, Node, Observed, Region, Sites, Value};
use metal2vulkan::metal::{PixelFormat, SamplerMipFilter};

use super::extended_range_targets::{fixture, fixture_inputs, not_read, shader_refs};
use super::mesh_draws::answers;

/// The owned fixture.
const FIXTURE: &str = "mesh_resources";
const OBJECT: &str = "mesh_resources_object";
const MESH: &str = "mesh_resources_mesh";
const FRAGMENT: &str = "mesh_resources_fragment";

/// The target's side, and texture 0's, in texels.
const SIDE: u32 = 4;

/// Texture 1's side and its levels.
const LEVEL_SIDE: u32 = 8;
const LEVELS: u32 = 4;

/// The offset `moved` moves each buffer to.
const MOVED: u64 = 256;

/// What one stage is bound: the number its words start from, and its clamps in `moved`.
#[derive(Clone, Copy)]
struct Stage {
    name: &'static str,
    base: u32,
    clamp: LodClamp,
}

const STAGES: [Stage; 2] = [
    Stage {
        name: "object",
        base: 0x100,
        clamp: LodClamp::new(1.0, 2.0),
    },
    Stage {
        name: "mesh",
        base: 0x200,
        clamp: LodClamp::new(0.0, 1.0),
    },
];

impl Stage {
    /// Buffer 0: a word at offset 0 and another at [`MOVED`], every other one 0.
    fn buffer(self) -> Vec<u8> {
        let mut bytes = vec![0u8; MOVED as usize + 16];
        for (at, word) in [(0, self.base + 1), (MOVED as usize, self.base + 2)] {
            bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
        bytes
    }

    /// The inline bytes of buffer 1.
    fn inline(self) -> Vec<u8> {
        (self.base + 3).to_le_bytes().to_vec()
    }

    /// Texture 0's texels, each its place past the stage's number.
    fn texels(self) -> Vec<u8> {
        let texels = self.base + 0x40..self.base + 0x40 + SIDE * SIDE;
        texels.flat_map(u32::to_le_bytes).collect()
    }
}

/// Every level of texture 1, its texels the level's number.
fn levels() -> Vec<Vec<u8>> {
    let level = |level: u32| {
        let side = LEVEL_SIDE >> level;
        (level as f32).to_le_bytes().repeat((side * side) as usize)
    };
    (0..LEVELS).map(level).collect()
}

/// The one sampler state.
fn sampler() -> SamplerSpec {
    SamplerSpec::new().mipped(SamplerMipFilter::Nearest)
}

/// The target's whole level.
fn layout() -> ByteLayout {
    let pitch = SIDE * TARGET_TEXEL;
    ByteLayout {
        region: Region::Texture {
            level: 0,
            slice: 0,
            aspect: Aspect::Color,
            sample: 0,
            origin: [0, 0, 0],
            size: [SIDE, SIDE, 1],
        },
        element: Element::U32,
        row_offset: 0,
        row_elements: pitch / 4,
        row_pitch: pitch,
        rows: SIDE,
        image_pitch: pitch * SIDE,
        images: 1,
        gaps: Gaps::Compared,
    }
}

/// The clamp that keeps every level.
const EVERY_LEVEL: LodClamp = LodClamp::new(0.0, 16.0);

/// The draw every row ends with.
const DRAW: MeshStep = MeshStep::DrawThreadgroups {
    groups: [1; 3],
    object: [1; 3],
    mesh: [8, 1, 1],
};

/// What a row binds.
#[derive(Clone, Copy)]
struct Bound {
    pipeline: Handle,
    sampler: Handle,
    levels: Handle,
    /// Each stage's buffer 0 and texture 0, in [`STAGES`]' order.
    own: [(Handle, Handle); 2],
}

impl Bound {
    /// The calls of the row that moves the offsets and clamps the samplers where `moved`.
    fn steps(&self, moved: bool) -> Vec<MeshStep> {
        let [object, mesh] = STAGES;
        let [(object_buffer, object_texels), (mesh_buffer, mesh_texels)] = self.own;
        let (sampler, levels) = (self.sampler, self.levels);
        let clamp = |stage: Stage| moved.then_some(stage.clamp);
        let mut steps = vec![
            MeshStep::Pipeline(self.pipeline),
            MeshStep::ObjectBuffer {
                buffer: object_buffer,
                offset: 0,
                index: 0,
            },
            MeshStep::ObjectBytes {
                bytes: object.inline(),
                index: 1,
            },
            MeshStep::ObjectTexture {
                texture: object_texels,
                index: 0,
            },
            MeshStep::ObjectTexture {
                texture: levels,
                index: 1,
            },
            MeshStep::ObjectSampler {
                sampler,
                clamp: None,
                index: 0,
            },
            MeshStep::ObjectSampler {
                sampler,
                clamp: clamp(object),
                index: 1,
            },
            MeshStep::MeshBuffer {
                buffer: mesh_buffer,
                offset: 0,
                index: 0,
            },
            MeshStep::MeshBytes {
                bytes: mesh.inline(),
                index: 1,
            },
            MeshStep::MeshTexture {
                texture: mesh_texels,
                index: 0,
            },
            MeshStep::MeshTexture {
                texture: levels,
                index: 1,
            },
            MeshStep::MeshSampler {
                sampler,
                clamp: None,
                index: 0,
            },
            MeshStep::MeshSampler {
                sampler,
                clamp: clamp(mesh),
                index: 1,
            },
        ];
        if moved {
            steps.extend([
                MeshStep::ObjectBufferOffset {
                    offset: MOVED,
                    index: 0,
                },
                MeshStep::MeshBufferOffset {
                    offset: MOVED,
                    index: 0,
                },
            ]);
        }
        steps.push(DRAW);
        steps
    }

    /// The same row's calls by the range setters, `inline` each stage's buffer 1.
    fn range_steps(&self, inline: [Handle; 2], moved: bool) -> Vec<MeshStep> {
        let (sampler, levels) = (self.sampler, self.levels);
        let mut steps = vec![MeshStep::Pipeline(self.pipeline)];
        for (at, stage) in [MeshStage::Object, MeshStage::Mesh].into_iter().enumerate() {
            let (buffer, texels) = self.own[at];
            let mut range = |first, slots| {
                steps.push(MeshStep::Range {
                    stage,
                    first,
                    slots,
                });
            };
            if moved {
                range(0, MeshSlots::Buffers(vec![(inline[at], 0), (buffer, 0)]));
                range(1, MeshSlots::Buffers(vec![(inline[at], 0)]));
                range(0, MeshSlots::Buffers(vec![(buffer, MOVED)]));
                range(1, MeshSlots::Textures(vec![levels]));
                range(0, MeshSlots::Textures(vec![texels]));
                let clamps = [EVERY_LEVEL, STAGES[at].clamp];
                let samplers = clamps.map(|clamp| (sampler, clamp)).to_vec();
                range(0, MeshSlots::ClampedSamplers(samplers));
            } else {
                range(0, MeshSlots::Buffers(vec![(buffer, 0), (inline[at], 0)]));
                range(0, MeshSlots::Textures(vec![texels, levels]));
                range(0, MeshSlots::Samplers(vec![sampler; 2]));
            }
        }
        steps.push(DRAW);
        steps
    }
}

/// The case, over the setters of one slot or over those of a range.
pub struct MeshResources {
    ranges: bool,
}

/// Both cases.
pub fn all() -> Vec<MeshResources> {
    [false, true].map(|ranges| MeshResources { ranges }).into()
}

impl Case for MeshResources {
    fn name(&self) -> &'static str {
        match self.ranges {
            false => "mesh-resources",
            true => "mesh-resource-ranges",
        }
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // The notices site alone: every value still compares exactly.
        vec![crate::replay::notice_allowance(
            Degradation::PixelSamplerScaling.code(),
        )]
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        shader_refs(FIXTURE, &[OBJECT, MESH, FRAGMENT])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = fixture_inputs("mesh", FIXTURE)?;
        for stage in STAGES {
            let bytes = [stage.buffer(), stage.inline(), stage.texels()].concat();
            inputs.push(Input::bytes(format!("{}:resources", stage.name), &bytes));
            inputs.push(Input::bytes(
                format!("{}:clamps", stage.name),
                &stage.clamp.words(),
            ));
        }
        inputs.push(Input::bytes("texture:levels", &levels().concat()));
        inputs.push(Input::bytes("sampler", &sampler().words()));
        inputs.push(Input::bytes(
            "render-target",
            format!("RGBA32Uint {SIDE}x{SIDE} cleared to zero").as_bytes(),
        ));
        if self.ranges {
            inputs.push(Input::bytes("clamp:slot-0", &EVERY_LEVEL.words()));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let loaded = (fixture(FIXTURE, MESH).loaded()).map_err(|why| not_read("library", why))?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        let functions = MeshFunctions {
            object: Some(OBJECT),
            mesh: MESH,
            fragment: FRAGMENT,
            attachments: 1,
            depth: false,
            constants: None,
        };
        let pipeline = made(sites, "pipeline", side.mesh_pipeline(library, &functions))?;
        let sampler = made(sites, "sampler", side.sampler(&sampler()))?;
        let chain = levels();
        let uploads: Vec<Upload<'_>> = (chain.iter().zip(0..))
            .map(|(bytes, level)| {
                let side = LEVEL_SIDE >> level;
                Upload {
                    level,
                    slice: 0,
                    origin: [0, 0, 0],
                    size: [side, side, 1],
                    bytes,
                    row_pitch: side * 4,
                    rows: side,
                    image_pitch: 0,
                }
            })
            .collect();
        let request =
            TextureRequest::read_2d(PixelFormat::R32Float.as_raw(), LEVEL_SIDE, LEVEL_SIDE)
                .levels(LEVELS)
                .loaded(&uploads);
        let levels = made(sites, "texture/levels", side.texture(&request))?;
        let mut own = [(Handle(0), Handle(0)); 2];
        for (stage, own) in STAGES.iter().zip(&mut own) {
            let name = stage.name;
            own.0 = made(
                sites,
                &format!("buffer/{name}"),
                side.buffer(&stage.buffer()),
            )?;
            let texels = stage.texels();
            let upload = [Upload::level_0([SIDE; 2], SIDE * 4, SIDE, &texels)];
            let request =
                TextureRequest::read_2d(PixelFormat::R32Uint.as_raw(), SIDE, SIDE).loaded(&upload);
            own.1 = made(sites, &format!("texture/{name}"), side.texture(&request))?;
        }
        let bound = Bound {
            pipeline,
            sampler,
            levels,
            own,
        };
        let mut inline = [Handle(0); 2];
        if self.ranges {
            for (stage, inline) in STAGES.iter().zip(&mut inline) {
                let at = format!("buffer/{}-1", stage.name);
                *inline = made(sites, &at, side.buffer(&stage.inline()))?;
            }
        }
        for (row, moved) in [("bound", false), ("moved", true)] {
            let target = made(
                sites,
                &format!("target/{row}"),
                side.render_target(SIDE, SIDE),
            )?;
            let steps = match self.ranges {
                false => bound.steps(moved),
                true => bound.range_steps(inline, moved),
            };
            let outcome = call(
                sites,
                &format!("pass/{row}"),
                side.mesh_pass(&[target], None, &steps),
                |outcome| outcome.status.clone(),
            )?;
            sites.push(answers(&format!("program/{row}"), &steps, &outcome));
            let bytes = call(
                sites,
                &format!("read-back/{row}"),
                side.read_texture(target, [SIDE, SIDE], SIDE * TARGET_TEXEL),
                |_| Value::Absent,
            )?;
            sites.push(Node::leaf(
                format!("texels/{row}"),
                Observed::bytes(bytes, layout()),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::recording::only_outcome;

    /// Metal's range setters bind what its setters of one slot bind: each row's texels are the
    /// same in both recordings, and the two rows' differ.
    #[test]
    fn a_range_binds_what_its_slots_do() {
        let texels = |case: &str, row: &str| {
            let root = only_outcome(case).root;
            let node = root.child("texels").and_then(|node| node.child(row));
            let node = node.or_else(|| root.child(&format!("texels/{row}")));
            node.unwrap_or_else(|| panic!("{case}: no texels of {row}"))
                .observed
                .value
                .clone()
        };
        for row in ["bound", "moved"] {
            assert_eq!(
                texels("mesh-resources", row),
                texels("mesh-resource-ranges", row),
                "{row}"
            );
        }
        assert_ne!(
            texels("mesh-resource-ranges", "bound"),
            texels("mesh-resource-ranges", "moved")
        );
    }
}
