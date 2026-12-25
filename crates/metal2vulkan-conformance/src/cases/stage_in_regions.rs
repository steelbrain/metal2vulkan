//! The stage-in region a kernel's `[[stage_in]]` fetch clamps to, what a fetch takes where none was
//! set, what `[[grid_origin]]` and `[[grid_size]]` read of it, and a region the GPU wrote.
//!
//! The first two are one case each over their rows: the owned fixture `stage_in_regions` run once per row, each row
//! a step function, a step rate, a region, a grid, a threadgroup and the way the region is set.
//! Every row's words are a site of their own, laid out one row of the buffer per row of the grid,
//! so a diff names the thread whose fetch moved rather than a table.
//!
//! One site a row holds the whole output buffer, under a layout whose rows are the grid's rows and
//! whose image is the buffer: the grid's words compare element by element, so a diff names the
//! thread whose fetch moved, and the bytes past the last row compare as the layout's gaps, so
//! "the dispatch wrote nothing past its grid" is a fact the comparison checks rather than one
//! nobody looked at. Every byte of the buffer starts at the same fill on both sides.
//!
//! The fixture's `stage_in_region_word` writes its attribute plus `0x100` and
//! `stage_in_region_pair` writes `(a << 16) | b`, so the recording holds what Metal wrote through
//! the committed fixture, not an attribute a probe kernel reported. Buffer 1 holds `0x10 + e` at
//! element `e`, buffer 2 `0x200 + e`, and buffer 3 the index `20 + 2i` at `i`, each a `UInt` of
//! stride 4; the output buffer is bound at 0.
//!
//! Nothing here can fault a GPU: one compute pass a row, four buffers, no texture, no loop, and
//! every fetch inside its buffer.

use crate::case::{
    call, made, probe, Abort, Bindings, Case, Handle, Input, MetalSource, Side, StageInAttribute,
    StageInLayout, StageInRegion, StageInput,
};
use crate::compute_pass::{ComputePass, ComputeStep, Dispatching};
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::transcript::{ByteLayout, Element, Gaps, Node, Observed, Region, Sites, Value};
use metal2vulkan::metal::{AttributeFormat, StepFunction};

/// The fixture both entry points live in.
const FIXTURE: &str = "stage_in_regions";

/// The entry point one attribute runs.
const WORD: &str = "stage_in_region_word";

/// The entry point two attributes run.
const PAIR: &str = "stage_in_region_pair";

/// The byte every output buffer holds before a row runs, so the words no thread wrote are a
/// recorded value rather than whatever the allocator left.
const FILL: u8 = 0xee;

/// The output buffer's length, the same for every row: longer than any row's grid, so every row
/// also records that the dispatch wrote nothing past it.
const OUTPUT_BYTES: usize = 1024;

/// The elements each source buffer holds.
const ELEMENTS: u32 = 256;

/// The Metal buffer index the indexed steps read their indices from.
const INDEX_BUFFER: u32 = 3;

/// How a row sets the stage-in region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum How {
    /// `setStageInRegion:`.
    Direct,
    /// `setStageInRegionWithIndirectBuffer:indirectBufferOffset:`, from a buffer holding the
    /// region's six words.
    Indirect,
    /// `setStageInRegion:` of 8 x 8 x 1, then of the row's own region: the later call replaces the
    /// earlier.
    Twice,
    /// No region set.
    Unset,
}

/// One row: the layouts of buffers 1 (and 2) as `(step, rate)`, the region, the grid and the
/// threadgroup in x and y, and how the region is set. One layout runs [`WORD`], two [`PAIR`].
struct Row {
    name: &'static str,
    layouts: &'static [(StepFunction, u32)],
    origin: [u32; 3],
    size: [u32; 3],
    grid: [u32; 2],
    group: [u32; 2],
    how: How,
}

impl Row {
    /// The entry point the row's layouts choose.
    fn entry(&self) -> &'static str {
        match self.layouts.len() {
            1 => WORD,
            _ => PAIR,
        }
    }

    /// The row's stage-input descriptor: attribute `i` a `UInt` at offset 0 of buffer `i + 1`,
    /// whose layout has stride 4 and the row's step and rate; 32-bit indices at buffer 3.
    fn stage_input(&self) -> StageInput {
        let attributes = (0..)
            .zip(self.layouts)
            .map(|(attribute, _)| StageInAttribute {
                index: attribute,
                format: AttributeFormat::UInt,
                offset: 0,
                buffer_index: attribute + 1,
            })
            .collect();
        let layouts = (0..)
            .zip(self.layouts)
            .map(|(attribute, &(step_function, step_rate))| StageInLayout {
                buffer_index: attribute + 1,
                stride: Some(4),
                step_function,
                step_rate,
            })
            .collect();
        StageInput::new(attributes, layouts, INDEX_BUFFER)
    }

    /// The region's six words, as the indirect form reads them: the origin, then the size.
    fn region_words(&self) -> Vec<u8> {
        self.origin
            .iter()
            .chain(&self.size)
            .flat_map(|word| word.to_le_bytes())
            .collect()
    }

    /// The stage-in region calls the row makes, in order. `indirect` is the buffer holding
    /// [`Self::region_words`].
    fn stage_in(&self, indirect: Handle) -> Vec<StageInRegion> {
        let own = StageInRegion::Direct {
            origin: self.origin,
            size: self.size,
        };
        match self.how {
            How::Direct => vec![own],
            How::Indirect => vec![StageInRegion::Indirect {
                buffer: indirect,
                offset: 0,
            }],
            How::Twice => vec![
                StageInRegion::Direct {
                    origin: [0, 0, 0],
                    size: [8, 8, 1],
                },
                own,
            ],
            How::Unset => Vec::new(),
        }
    }

    /// Everything the row sets that is not a buffer's bytes: its layouts, region, grid,
    /// threadgroup and the calls that set the region. Its digest is one of the case's inputs, so a
    /// row whose parameters move is `Unrecorded` at that row rather than a quiet pass.
    fn parameters(&self) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend(self.entry().as_bytes());
        for &(step, rate) in self.layouts {
            bytes.extend(step.as_raw().to_le_bytes());
            bytes.extend(rate.to_le_bytes());
            bytes.extend(AttributeFormat::UInt.as_raw().to_le_bytes());
            // The attribute's offset and its layout's stride.
            bytes.extend(0u32.to_le_bytes());
            bytes.extend(4u32.to_le_bytes());
        }
        bytes.extend(self.region_words());
        for axis in self.grid.iter().chain(&self.group) {
            bytes.extend(axis.to_le_bytes());
        }
        bytes.extend(u32::from(self.how as u8).to_le_bytes());
        bytes
    }

    /// The layout the row's output buffer is read under: one row of the layout per row of the
    /// grid, so a diff names the thread by its position, and one image of the whole buffer, so
    /// every byte the grid did not reach is one of the layout's gaps and compares as well.
    fn layout(&self) -> ByteLayout {
        let pitch = self.grid[0] * 4;
        ByteLayout {
            region: Region::Buffer {
                offset: 0,
                length: OUTPUT_BYTES as u64,
            },
            element: Element::U32,
            row_offset: 0,
            row_elements: self.grid[0],
            row_pitch: pitch,
            rows: self.grid[1],
            image_pitch: OUTPUT_BYTES as u32,
            images: 1,
            gaps: Gaps::Compared,
        }
    }
}

/// Every row measured: its steps, region, grid, threadgroup and how the region is set.
///
/// The family is exhaustive in the directions that matter and small in every other: a step on x
/// and on y, a step rate of 1, 2 and 3, an origin inside and past the buffer's elements, a size of
/// 0, a size of 1, a size below the grid and a size equal to it, both axes of a 2D region, the
/// indexed steps at a step rate of 1, 2 and 3, a constant step, a region set indirectly and a
/// region set twice.
const ROWS: &[Row] = &[
    Row {
        name: "x_r8_g8",
        layouts: &[(StepFunction::ThreadPositionInGridX, 1)],
        origin: [0, 0, 0],
        size: [8, 1, 1],
        grid: [8, 1],
        group: [8, 1],
        how: How::Direct,
    },
    Row {
        name: "x_r6_g8",
        layouts: &[(StepFunction::ThreadPositionInGridX, 1)],
        origin: [0, 0, 0],
        size: [6, 1, 1],
        grid: [8, 1],
        group: [8, 1],
        how: How::Direct,
    },
    Row {
        name: "x_r6_g8_tg4",
        layouts: &[(StepFunction::ThreadPositionInGridX, 1)],
        origin: [0, 0, 0],
        size: [6, 1, 1],
        grid: [8, 1],
        group: [4, 1],
        how: How::Direct,
    },
    Row {
        name: "x_o2_r4_g8",
        layouts: &[(StepFunction::ThreadPositionInGridX, 1)],
        origin: [2, 0, 0],
        size: [4, 1, 1],
        grid: [8, 1],
        group: [8, 1],
        how: How::Direct,
    },
    Row {
        name: "x_r0_g4",
        layouts: &[(StepFunction::ThreadPositionInGridX, 1)],
        origin: [0, 0, 0],
        size: [0, 1, 1],
        grid: [4, 1],
        group: [4, 1],
        how: How::Direct,
    },
    Row {
        name: "x_o3_r0_g4",
        layouts: &[(StepFunction::ThreadPositionInGridX, 1)],
        origin: [3, 0, 0],
        size: [0, 1, 1],
        grid: [4, 1],
        group: [4, 1],
        how: How::Direct,
    },
    Row {
        name: "x_rate2_r2_g8",
        layouts: &[(StepFunction::ThreadPositionInGridX, 2)],
        origin: [0, 0, 0],
        size: [2, 1, 1],
        grid: [8, 1],
        group: [8, 1],
        how: How::Direct,
    },
    Row {
        name: "x_rate2_r5_g8",
        layouts: &[(StepFunction::ThreadPositionInGridX, 2)],
        origin: [0, 0, 0],
        size: [5, 1, 1],
        grid: [8, 1],
        group: [8, 1],
        how: How::Direct,
    },
    Row {
        name: "x_ind_r6_g8",
        layouts: &[(StepFunction::ThreadPositionInGridX, 1)],
        origin: [0, 0, 0],
        size: [6, 1, 1],
        grid: [8, 1],
        group: [8, 1],
        how: How::Indirect,
    },
    Row {
        name: "x_twice_r6_g8",
        layouts: &[(StepFunction::ThreadPositionInGridX, 1)],
        origin: [0, 0, 0],
        size: [6, 1, 1],
        grid: [8, 1],
        group: [8, 1],
        how: How::Twice,
    },
    Row {
        name: "y_r3_g2x6",
        layouts: &[(StepFunction::ThreadPositionInGridY, 1)],
        origin: [0, 0, 0],
        size: [1, 3, 1],
        grid: [2, 6],
        group: [2, 6],
        how: How::Direct,
    },
    Row {
        name: "y_o1_r3_g2x6",
        layouts: &[(StepFunction::ThreadPositionInGridY, 1)],
        origin: [0, 1, 0],
        size: [1, 3, 1],
        grid: [2, 6],
        group: [2, 6],
        how: How::Direct,
    },
    Row {
        name: "xy_r3x2_g4x4",
        layouts: &[
            (StepFunction::ThreadPositionInGridX, 1),
            (StepFunction::ThreadPositionInGridY, 1),
        ],
        origin: [0, 0, 0],
        size: [3, 2, 1],
        grid: [4, 4],
        group: [4, 4],
        how: How::Direct,
    },
    Row {
        name: "xy_o1x1_r2x2_g4x4",
        layouts: &[
            (StepFunction::ThreadPositionInGridX, 1),
            (StepFunction::ThreadPositionInGridY, 1),
        ],
        origin: [1, 1, 0],
        size: [2, 2, 1],
        grid: [4, 4],
        group: [4, 4],
        how: How::Direct,
    },
    Row {
        name: "xy_r0x2_g4x4",
        layouts: &[
            (StepFunction::ThreadPositionInGridX, 1),
            (StepFunction::ThreadPositionInGridY, 1),
        ],
        origin: [0, 0, 0],
        size: [0, 2, 1],
        grid: [4, 4],
        group: [4, 4],
        how: How::Direct,
    },
    Row {
        name: "xi_r6_g8",
        layouts: &[(StepFunction::ThreadPositionInGridXIndexed, 1)],
        origin: [0, 0, 0],
        size: [6, 1, 1],
        grid: [8, 1],
        group: [8, 1],
        how: How::Direct,
    },
    Row {
        name: "xi_o2_r4_g8",
        layouts: &[(StepFunction::ThreadPositionInGridXIndexed, 1)],
        origin: [2, 0, 0],
        size: [4, 1, 1],
        grid: [8, 1],
        group: [8, 1],
        how: How::Direct,
    },
    Row {
        name: "xi_r0_g4",
        layouts: &[(StepFunction::ThreadPositionInGridXIndexed, 1)],
        origin: [0, 0, 0],
        size: [0, 1, 1],
        grid: [4, 1],
        group: [4, 1],
        how: How::Direct,
    },
    Row {
        name: "yi_r3_g2x6",
        layouts: &[(StepFunction::ThreadPositionInGridYIndexed, 1)],
        origin: [0, 0, 0],
        size: [1, 3, 1],
        grid: [2, 6],
        group: [2, 6],
        how: How::Direct,
    },
    Row {
        name: "yi_o1_r3_g2x6",
        layouts: &[(StepFunction::ThreadPositionInGridYIndexed, 1)],
        origin: [0, 1, 0],
        size: [1, 3, 1],
        grid: [2, 6],
        group: [2, 6],
        how: How::Direct,
    },
    Row {
        name: "c_r6_g8",
        layouts: &[(StepFunction::Constant, 0)],
        origin: [0, 0, 0],
        size: [6, 1, 1],
        grid: [8, 1],
        group: [8, 1],
        how: How::Direct,
    },
    Row {
        name: "c_r0_g4",
        layouts: &[(StepFunction::Constant, 0)],
        origin: [0, 0, 0],
        size: [0, 1, 1],
        grid: [4, 1],
        group: [4, 1],
        how: How::Direct,
    },
    Row {
        name: "x_r1_g4",
        layouts: &[(StepFunction::ThreadPositionInGridX, 1)],
        origin: [0, 0, 0],
        size: [1, 1, 1],
        grid: [4, 1],
        group: [4, 1],
        how: How::Direct,
    },
    Row {
        name: "x_rate2_o1_r2_g8",
        layouts: &[(StepFunction::ThreadPositionInGridX, 2)],
        origin: [1, 0, 0],
        size: [2, 1, 1],
        grid: [8, 1],
        group: [8, 1],
        how: How::Direct,
    },
    Row {
        name: "x_rate2_o3_r0_g8",
        layouts: &[(StepFunction::ThreadPositionInGridX, 2)],
        origin: [3, 0, 0],
        size: [0, 1, 1],
        grid: [8, 1],
        group: [8, 1],
        how: How::Direct,
    },
    Row {
        name: "x_rate3_o2_r3_g12",
        layouts: &[(StepFunction::ThreadPositionInGridX, 3)],
        origin: [2, 0, 0],
        size: [3, 1, 1],
        grid: [12, 1],
        group: [12, 1],
        how: How::Direct,
    },
    Row {
        name: "y_rate2_o1_r2_g2x8",
        layouts: &[(StepFunction::ThreadPositionInGridY, 2)],
        origin: [0, 1, 0],
        size: [1, 2, 1],
        grid: [2, 8],
        group: [2, 8],
        how: How::Direct,
    },
    Row {
        name: "xi_o2_r0_g4",
        layouts: &[(StepFunction::ThreadPositionInGridXIndexed, 1)],
        origin: [2, 0, 0],
        size: [0, 1, 1],
        grid: [4, 1],
        group: [4, 1],
        how: How::Direct,
    },
    Row {
        name: "xi_rate2_o1_r3_g8",
        layouts: &[(StepFunction::ThreadPositionInGridXIndexed, 2)],
        origin: [1, 0, 0],
        size: [3, 1, 1],
        grid: [8, 1],
        group: [8, 1],
        how: How::Direct,
    },
    Row {
        name: "xi_rate3_o2_r4_g12",
        layouts: &[(StepFunction::ThreadPositionInGridXIndexed, 3)],
        origin: [2, 0, 0],
        size: [4, 1, 1],
        grid: [12, 1],
        group: [12, 1],
        how: How::Direct,
    },
    Row {
        name: "yi_rate2_o1_r2_g2x8",
        layouts: &[(StepFunction::ThreadPositionInGridYIndexed, 2)],
        origin: [0, 1, 0],
        size: [1, 2, 1],
        grid: [2, 8],
        group: [2, 8],
        how: How::Direct,
    },
];

/// The rows of a dispatch on an encoder that never sets a region: each step function a fetch may use,
/// over a grid whose every thread's element lies in its buffer.
const UNSET: &[Row] = &[
    Row {
        name: "x_g8",
        layouts: &[(StepFunction::ThreadPositionInGridX, 1)],
        origin: [0; 3],
        size: [0; 3],
        grid: [8, 1],
        group: [8, 1],
        how: How::Unset,
    },
    Row {
        name: "x_rate2_g8_tg4",
        layouts: &[(StepFunction::ThreadPositionInGridX, 2)],
        origin: [0; 3],
        size: [0; 3],
        grid: [8, 1],
        group: [4, 1],
        how: How::Unset,
    },
    Row {
        name: "y_g2x6",
        layouts: &[(StepFunction::ThreadPositionInGridY, 1)],
        origin: [0; 3],
        size: [0; 3],
        grid: [2, 6],
        group: [2, 6],
        how: How::Unset,
    },
    Row {
        name: "xy_g4x4",
        layouts: &[
            (StepFunction::ThreadPositionInGridX, 1),
            (StepFunction::ThreadPositionInGridY, 1),
        ],
        origin: [0; 3],
        size: [0; 3],
        grid: [4, 4],
        group: [4, 4],
        how: How::Unset,
    },
    Row {
        name: "xi_g8",
        layouts: &[(StepFunction::ThreadPositionInGridXIndexed, 1)],
        origin: [0; 3],
        size: [0; 3],
        grid: [8, 1],
        group: [8, 1],
        how: How::Unset,
    },
    Row {
        name: "yi_rate2_g2x6",
        layouts: &[(StepFunction::ThreadPositionInGridYIndexed, 2)],
        origin: [0; 3],
        size: [0; 3],
        grid: [2, 6],
        group: [2, 6],
        how: How::Unset,
    },
    Row {
        name: "c_g8",
        layouts: &[(StepFunction::Constant, 0)],
        origin: [0; 3],
        size: [0; 3],
        grid: [8, 1],
        group: [8, 1],
        how: How::Unset,
    },
];

/// Source buffer `index`'s bytes: buffer 1 holds `0x10 + e`, buffer 2 `0x200 + e`, and buffer 3
/// the index `20 + 2e`, each a `UInt` at element `e`.
fn source(index: u32) -> Vec<u8> {
    (0..ELEMENTS)
        .flat_map(|element| {
            let word = match index {
                1 => 0x10 + element,
                2 => 0x200 + element,
                _ => 20 + 2 * element,
            };
            word.to_le_bytes()
        })
        .collect()
}

/// A case over rows.
pub struct StageInRegions {
    name: &'static str,
    rows: &'static [Row],
}

/// The case of the regions set.
pub fn stage_in_region_clamps() -> StageInRegions {
    StageInRegions {
        name: "stage-in-region-clamps",
        rows: ROWS,
    }
}

/// The case of no region set.
pub fn stage_in_region_unset() -> StageInRegions {
    StageInRegions {
        name: "stage-in-region-unset",
        rows: UNSET,
    }
}

impl StageInRegions {
    /// The fixture, under the entry point `entry`.
    fn fixture(entry: &'static str) -> Fixture {
        Fixture {
            name: FIXTURE,
            entry,
        }
    }
}

impl Case for StageInRegions {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = Vec::new();
        for entry in [WORD, PAIR] {
            shaders.extend(Self::fixture(entry).shaders(&[entry])?);
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let fixture = Self::fixture(WORD);
        let mut inputs = fixture.inputs()?;
        inputs.extend([
            // The output buffer every row starts from, so the words no thread wrote are part of
            // the answer rather than whatever was there.
            Input::bytes("buffer:0", &vec![FILL; OUTPUT_BYTES]),
        ]);
        for index in 1..=3 {
            inputs.push(Input::bytes(format!("buffer:{index}"), &source(index)));
        }
        for row in self.rows {
            inputs.push(Input::bytes(format!("row:{}", row.name), &row.parameters()));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = Self::fixture(WORD).library(side, sites, "library")?;
        let sources: Vec<Handle> = (1..=3)
            .map(|index| {
                made(
                    sites,
                    &format!("buffer/{index}"),
                    side.buffer(&source(index)),
                )
            })
            .collect::<Result<Vec<Handle>, Abort>>()?;

        for row in self.rows {
            let at = |site: &str| format!("{}/{site}", row.name);
            // A pipeline or a dispatch either side refuses is recorded at its own site and the
            // sweep carries on, so one refused row compares as a refusal there while every other
            // row still compares. The row stops at its refusal: the sites after it are the other
            // side's alone, which the comparison folds under the refusal (`compare`'s walk).
            let Some(pipeline) = probe(
                sites,
                &at("pipeline"),
                side.compute_pipeline_with_stage_input(library, row.entry(), &row.stage_input()),
                |_| Value::Absent,
            ) else {
                continue;
            };
            let output = made(
                sites,
                &at("buffer/0"),
                side.buffer(&vec![FILL; OUTPUT_BYTES]),
            )?;
            let indirect = made(
                sites,
                &at("buffer/region"),
                side.buffer(&row.region_words()),
            )?;
            let mut bound = vec![output];
            bound.extend(&sources);
            let Some(command_buffer) = probe(
                sites,
                &at("dispatch"),
                side.dispatch_threads(
                    pipeline,
                    &Bindings::buffers(&bound),
                    &row.stage_in(indirect),
                    [row.grid[0], row.grid[1], 1],
                    [row.group[0], row.group[1], 1],
                ),
                |_| Value::Absent,
            ) else {
                continue;
            };
            call(
                sites,
                &at("status"),
                side.wait(command_buffer),
                Clone::clone,
            )?;
            let bytes = call(
                sites,
                &at("read-back"),
                side.read_buffer(output, 0, OUTPUT_BYTES),
                |_| Value::Absent,
            )?;
            sites.push(
                Node::branch(row.name, Vec::new())
                    .with(Node::leaf("output", Observed::bytes(bytes, row.layout()))),
            );
        }
        Ok(())
    }
}

/// What a kernel's `[[grid_origin]]` and `[[grid_size]]` read, on an encoder that set no region and on
/// one that set one between two that did not.
pub struct StageInRegionReads;

impl StageInRegionReads {
    /// The kernel that stores the region's origin and size, two `ushort`s each, at every thread.
    const KERNEL: Fixture = Fixture {
        name: "kernel_stage_in",
        entry: "stage_in_region_short",
    };

    /// The dispatches, each on an encoder of its own: the region it sets.
    const READS: [(&'static str, Option<[[u32; 3]; 2]>); 3] = [
        ("unset", None),
        ("set", Some([[3, 5, 7], [11, 13, 1]])),
        ("unset-again", None),
    ];

    /// The threads of a dispatch.
    const THREADS: u32 = 8;

    /// The bytes they write.
    const BYTES: usize = 8 * Self::THREADS as usize;
}

impl Case for StageInRegionReads {
    fn name(&self) -> &'static str {
        "stage-in-region-reads"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        Self::KERNEL.shaders(&[Self::KERNEL.entry])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = Self::KERNEL.inputs()?;
        for (name, region) in Self::READS {
            let words: Vec<u8> = (region.iter().flatten().flatten())
                .flat_map(|word| word.to_le_bytes())
                .collect();
            inputs.push(Input::bytes(format!("region:{name}"), &words));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = Self::KERNEL.library(side, sites, "library")?;
        let pipeline = made(
            sites,
            "pipeline",
            side.compute_pipeline(library, Self::KERNEL.entry),
        )?;
        for (name, region) in Self::READS {
            let at = |site: &str| format!("{name}/{site}");
            let output = made(sites, &at("buffer"), side.buffer(&[FILL; Self::BYTES]))?;
            let regions: Vec<StageInRegion> = (region.into_iter())
                .map(|[origin, size]| StageInRegion::Direct { origin, size })
                .collect();
            let Some(command_buffer) = probe(
                sites,
                &at("dispatch"),
                side.dispatch_threads(
                    pipeline,
                    &Bindings::buffers(&[output]),
                    &regions,
                    [Self::THREADS, 1, 1],
                    [4, 1, 1],
                ),
                |_| Value::Absent,
            ) else {
                continue;
            };
            call(
                sites,
                &at("status"),
                side.wait(command_buffer),
                Clone::clone,
            )?;
            let bytes = call(
                sites,
                &at("read-back"),
                side.read_buffer(output, 0, Self::BYTES),
                |_| Value::Absent,
            )?;
            let layout = ByteLayout {
                region: Region::Buffer {
                    offset: 0,
                    length: Self::BYTES as u64,
                },
                element: Element::U16,
                row_offset: 0,
                row_elements: 4,
                row_pitch: 8,
                rows: Self::THREADS,
                image_pitch: Self::BYTES as u32,
                images: 1,
                gaps: Gaps::Compared,
            };
            sites.push(
                Node::branch(name, Vec::new())
                    .with(Node::leaf("output", Observed::bytes(bytes, layout))),
            );
        }
        Ok(())
    }
}

/// A stage-in region read from a buffer the same encoder's dispatches write: a region written, the
/// buffer named once, and the dispatches behind it, by threads and by indirect threadgroups, of the
/// kernel that stores its `[[grid_origin]]` and `[[grid_size]]` and of one that fetches by it; a second
/// region written over the first with no other call; a region set by value in its place; and the
/// buffer named again.
pub struct StageInRegionWritten;

impl StageInRegionWritten {
    /// The kernel that stores the region.
    const READS: Fixture = StageInRegionReads::KERNEL;

    /// The kernel that fetches by it.
    const FETCHES: Fixture = Fixture {
        name: FIXTURE,
        entry: WORD,
    };

    /// The kernel that writes it.
    const WRITES: Fixture = Fixture {
        name: "compute_orders",
        entry: "copy_words",
    };

    /// The regions the GPU writes, each six words: the origin, then the size.
    const REGIONS: [[u32; 6]; 2] = [[3, 5, 7, 11, 13, 1], [17, 0, 2, 4, 19, 4]];

    /// The region set by value.
    const SET: [[u32; 3]; 2] = [[23, 29, 0], [2, 37, 1]];

    /// Where in its buffer the region lies.
    const AT: u64 = 20;

    /// The threads of a reading dispatch, in threadgroups of [`Self::GROUP`].
    const THREADS: u32 = 8;
    const GROUP: u32 = 4;

    /// The bytes of the output each reading dispatch owns: the region's kernel writes 8 a thread, the
    /// fetching one 4.
    const EACH: usize = 8 * Self::THREADS as usize;

    /// The reading dispatches: each one's site, and whether it fetches.
    const DISPATCHES: [(&'static str, bool); 9] = [
        ("first-by-threads", false),
        ("first-indirect", false),
        ("first-fetched", true),
        ("second-by-threads", false),
        ("second-indirect", false),
        ("second-fetched", true),
        ("set-by-value", false),
        ("named-again", false),
        ("named-again-fetched-indirect", true),
    ];

    /// The buffers the case makes: the regions' words, the buffer the GPU writes them into, which
    /// holds other words first, an indirect dispatch's threadgroups, the elements fetched, and the
    /// output.
    fn buffers() -> [Vec<u8>; 5] {
        let bytes = |words: &[u32]| words.iter().flat_map(|word| word.to_le_bytes()).collect();
        [
            bytes(Self::REGIONS.as_flattened()),
            bytes(&[0x51; 16]),
            bytes(&[Self::THREADS / Self::GROUP, 1, 1]),
            source(1),
            vec![FILL; Self::EACH * Self::DISPATCHES.len()],
        ]
    }

    /// The fetching kernel's stage input: a `UInt` at offset 0 of buffer 1's 4-byte elements, a step
    /// a thread along x.
    fn stage_input() -> StageInput {
        let attribute = StageInAttribute {
            index: 0,
            format: AttributeFormat::UInt,
            offset: 0,
            buffer_index: 1,
        };
        let layout = StageInLayout {
            buffer_index: 1,
            stride: Some(4),
            step_function: StepFunction::ThreadPositionInGridX,
            step_rate: 1,
        };
        StageInput::new(vec![attribute], vec![layout], INDEX_BUFFER)
    }

    /// The pass, over the writing, the reading and the fetching kernel's states and
    /// [`Self::buffers`]' buffers.
    fn pass(states: [Handle; 3], buffers: [Handle; 5]) -> Vec<ComputeStep> {
        let [writes, reads, fetches] = states;
        let [from, region, groups, elements, output] = buffers;
        let mut steps = Vec::new();
        let write = |steps: &mut Vec<ComputeStep>, k: u64| {
            steps.extend([
                ComputeStep::Pipeline(writes),
                ComputeStep::Buffer {
                    buffer: from,
                    offset: 24 * k,
                    index: 0,
                },
                ComputeStep::Buffer {
                    buffer: region,
                    offset: Self::AT,
                    index: 1,
                },
                ComputeStep::DispatchThreads {
                    grid: [6, 1, 1],
                    threads: [6, 1, 1],
                },
            ]);
        };
        let named = ComputeStep::StageInRegionIndirect {
            buffer: region,
            offset: Self::AT,
        };
        for (k, (site, fetched)) in Self::DISPATCHES.into_iter().enumerate() {
            match site {
                "first-by-threads" => {
                    write(&mut steps, 0);
                    steps.push(named.clone());
                }
                "second-by-threads" => write(&mut steps, 1),
                "set-by-value" => {
                    let [origin, size] = Self::SET;
                    steps.push(ComputeStep::StageInRegion { origin, size });
                }
                "named-again" => steps.push(named.clone()),
                _ => {}
            }
            // Metal's validation names a state or a buffer set again.
            if k == 0 || fetched != Self::DISPATCHES[k - 1].1 || site == "second-by-threads" {
                steps.push(ComputeStep::Pipeline(match fetched {
                    true => fetches,
                    false => reads,
                }));
            }
            steps.push(ComputeStep::Buffer {
                buffer: output,
                offset: (Self::EACH * k) as u64,
                index: 0,
            });
            if fetched && site != "named-again-fetched-indirect" {
                steps.push(ComputeStep::Buffer {
                    buffer: elements,
                    offset: 0,
                    index: 1,
                });
            }
            let threads = [Self::GROUP, 1, 1];
            steps.push(match site.ends_with("indirect") {
                true => ComputeStep::DispatchThreadgroupsIndirect {
                    buffer: groups,
                    offset: 0,
                    threads,
                },
                false => ComputeStep::DispatchThreads {
                    grid: [Self::THREADS, 1, 1],
                    threads,
                },
            });
        }
        steps
    }
}

impl Case for StageInRegionWritten {
    fn name(&self) -> &'static str {
        "stage-in-region-the-gpu-wrote"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = Vec::new();
        for fixture in [Self::WRITES, Self::READS, Self::FETCHES] {
            shaders.extend(fixture.shaders(&[fixture.entry])?);
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = Vec::new();
        for fixture in [Self::WRITES, Self::READS, Self::FETCHES] {
            let mut own = fixture.inputs()?;
            for input in &mut own {
                input.name = format!("{}:{}", fixture.name, input.name);
            }
            inputs.extend(own);
        }
        for (at, bytes) in Self::buffers().iter().enumerate() {
            inputs.push(Input::bytes(format!("buffer:{at}"), bytes));
        }
        let steps = Self::pass([Handle(0); 3], [Handle(0); 5]);
        let pass = ComputePass {
            dispatching: Dispatching::Serial,
            steps: &steps,
        };
        inputs.push(Input::bytes("pass", &pass.words()));
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let mut states = [Handle(0); 3];
        for (state, fixture) in states
            .iter_mut()
            .zip([Self::WRITES, Self::READS, Self::FETCHES])
        {
            let entry = fixture.entry;
            let library = fixture.library(side, sites, &format!("library/{entry}"))?;
            let answered = match entry {
                WORD => {
                    side.compute_pipeline_with_stage_input(library, entry, &Self::stage_input())
                }
                _ => side.compute_pipeline(library, entry),
            };
            *state = made(sites, &format!("pipeline/{entry}"), answered)?;
        }
        let mut buffers = [Handle(0); 5];
        for (at, (buffer, bytes)) in buffers.iter_mut().zip(Self::buffers()).enumerate() {
            *buffer = made(sites, &format!("buffer/{at}"), side.buffer(&bytes))?;
        }
        let steps = Self::pass(states, buffers);
        let pass = ComputePass {
            dispatching: Dispatching::Serial,
            steps: &steps,
        };
        let outcome = made(sites, "pass", side.compute_pass(&pass))?;
        sites.push(outcome.work("outcome", &steps));
        if let Some((at, failure)) = outcome.first_refusal() {
            return Err(Abort {
                at: format!("outcome/step/{at}/{}", steps[at].call()),
                failure: failure.clone(),
            });
        }
        for (k, (site, fetched)) in Self::DISPATCHES.into_iter().enumerate() {
            let bytes = call(
                sites,
                &format!("read-back/{site}"),
                side.read_buffer(buffers[4], (Self::EACH * k) as u64, Self::EACH),
                |_| Value::Absent,
            )?;
            let element = match fetched {
                true => Element::U32,
                false => Element::U16,
            };
            let layout = ByteLayout::buffer(0, Self::EACH as u64, element);
            sites.push(Node::leaf(site, Observed::bytes(bytes, layout)));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// The bytes a row's grid writes: one word a thread.
    fn written(row: &Row) -> usize {
        row.grid[0] as usize * row.grid[1] as usize * 4
    }

    /// Every row's grid fits the output buffer, which the row's layout covers whole: a row whose
    /// grid outgrew [`OUTPUT_BYTES`] would read past the buffer rather than compare.
    #[test]
    fn every_rows_grid_fits_its_output_buffer() {
        for row in ROWS.iter().chain(UNSET) {
            assert!(
                written(row) <= OUTPUT_BYTES,
                "{}: its grid writes {} bytes of {OUTPUT_BYTES}",
                row.name,
                written(row)
            );
            assert!(
                row.layout().extent() <= OUTPUT_BYTES,
                "{}: its layout reaches {} bytes of {OUTPUT_BYTES}",
                row.name,
                row.layout().extent()
            );
        }
    }

    /// The rows' names are distinct, since each names a site of the transcript and the comparison
    /// pairs the sides' sites by name.
    #[test]
    fn the_rows_name_distinct_sites() {
        for rows in [ROWS, UNSET] {
            let named: BTreeSet<&str> = rows.iter().map(|row| row.name).collect();
            assert_eq!(named.len(), rows.len());
        }
    }

    /// Each row's parameters digest differently, so the input fingerprint tells the rows apart:
    /// two rows that fed one digest would let a recording of one stand for the other.
    #[test]
    fn the_rows_parameters_are_distinct() {
        let digests: BTreeSet<String> = ROWS
            .iter()
            .chain(UNSET)
            .map(|row| crate::sha256_hex(&row.parameters()))
            .collect();
        assert_eq!(digests.len(), ROWS.len() + UNSET.len());
    }
}
