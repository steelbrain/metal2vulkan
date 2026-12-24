//! A kernel that writes through its explicit imageblock's cell pointer past the layout's data
//! size: what each cell holds.
//!
//! The owned fixture `kernel_imageblock_wide_access` has two kernels. `ib_half_cell` declares a
//! cell of one `half` and stores a `half2` through its pointer; `ib_half2_cell` declares the
//! `half2` it stores. Each thread stores its own position, and after the imageblock barrier each
//! threadgroup's first thread writes the 8 by 8 slice at its threadgroup's origin. Metal's cells
//! hold the whole store under either layout.
//!
//! A row is one kernel: one pass that sets an 8 by 8 imageblock and runs two whole threadgroups,
//! then the 16 by 8 `RG16Float` texture whole. Every texel holds [`FILL`] before the pass. Every
//! value is exact in a half. Nothing here can fault a GPU: loop-free kernels, every slice inside
//! the texture, and a cell of 8 bytes on Metal for either layout.

use crate::case::{
    call, made, Abort, Case, Handle, Input, MetalSource, Side, TextureRole, TextureSpec,
};
use crate::compute_pass::{ComputePass, ComputeStep, Dispatching};
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::transcript::{Aspect, ByteLayout, Element, Gaps, Node, Observed, Sites, Value};
use metal2vulkan::metal::PixelFormat;

/// The fixture and its first kernel.
const FIXTURE: Fixture = Fixture {
    name: "kernel_imageblock_wide_access",
    entry: "ib_half_cell",
};

/// The rows' kernels.
const KERNELS: [&str; 2] = ["ib_half_cell", "ib_half2_cell"];

/// A threadgroup's threads along x and y, which is the imageblock's extent too.
const GROUP: u32 = 8;

/// The grid, and the texture's extent: two threadgroups.
const SIZE: [u32; 2] = [2 * GROUP, GROUP];

/// Bytes of a row of `RG16Float` texels.
const ROW_PITCH: u32 = SIZE[0] * 4;

/// The byte every texel holds before the pass.
const FILL: u8 = 0xbc;

/// The texture's bytes.
const BYTES: usize = (ROW_PITCH * SIZE[1]) as usize;

fn spec() -> TextureSpec {
    TextureSpec::new(PixelFormat::RG16Float, SIZE, ROW_PITCH, TextureRole::Write)
}

fn steps(pipeline: Handle, texture: Handle) -> Vec<ComputeStep> {
    vec![
        ComputeStep::Pipeline(pipeline),
        ComputeStep::Texture { texture, index: 0 },
        ComputeStep::ImageblockSize {
            width: GROUP,
            height: GROUP,
        },
        ComputeStep::DispatchThreads {
            grid: [SIZE[0], SIZE[1], 1],
            threads: [GROUP, GROUP, 1],
        },
    ]
}

/// The case.
pub struct ImageblockCells;

impl Case for ImageblockCells {
    fn name(&self) -> &'static str {
        "compute-imageblock-cell-past-its-layout"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        FIXTURE.shaders(&KERNELS)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let steps = steps(Handle(0), Handle(0));
        let pass = ComputePass {
            dispatching: Dispatching::Serial,
            steps: &steps,
        };
        let mut inputs = FIXTURE.inputs()?;
        inputs.extend([
            Input::bytes("texture:fill", &[FILL; BYTES]),
            Input::bytes("pass", &pass.words()),
        ]);
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = FIXTURE.library(side, sites, "library")?;
        for kernel in KERNELS {
            let at = |site: &str| format!("{kernel}/{site}");
            let pipeline = made(
                sites,
                &at("pipeline"),
                side.compute_pipeline(library, kernel),
            )?;
            let texture = made(
                sites,
                &at("texture"),
                side.texture_2d_in_role(&spec(), &[FILL; BYTES]),
            )?;
            let steps = steps(pipeline, texture);
            let outcome = made(
                sites,
                &at("pass"),
                side.compute_pass(&ComputePass {
                    dispatching: Dispatching::Serial,
                    steps: &steps,
                }),
            )?;
            sites.value(&at("status"), outcome.status.clone());
            if let Some((step, failure)) = outcome.first_refusal() {
                return Err(Abort {
                    at: at(&format!("outcome/step/{step}")),
                    failure: failure.clone(),
                });
            }
            let bytes = call(
                sites,
                &at("read-back"),
                side.read_texture(texture, SIZE, ROW_PITCH),
                |_| Value::Absent,
            )?;
            let layout = ByteLayout::image(
                Aspect::Color,
                SIZE,
                Element::U16,
                SIZE[0] * 2,
                ROW_PITCH,
                Gaps::Compared,
            );
            sites.push(Node::leaf(kernel, Observed::bytes(bytes, layout)));
        }
        Ok(())
    }
}
