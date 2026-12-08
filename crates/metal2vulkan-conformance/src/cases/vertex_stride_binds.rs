//! The render encoder's four `attributeStride` setters and its plain setters, at the strides a
//! draw's vertex fetch reads through a vertex buffer layout of `MTLBufferLayoutStrideDynamic`, and
//! the same calls against a layout of a fixed stride.
//!
//! `MTLRenderCommandEncoder` binds a vertex buffer with a stride four ways:
//! `setVertexBuffer:offset:attributeStride:atIndex:`,
//! `setVertexBuffers:offsets:attributeStrides:withRange:`,
//! `setVertexBufferOffset:attributeStride:atIndex:` and
//! `setVertexBytes:length:attributeStride:atIndex:`. The header asks for them only where the index
//! is a layout of the vertex descriptor whose stride is `MTLBufferLayoutStrideDynamic`, and for
//! `MTLAttributeStrideStatic` at every other index of a range. These cases ask what a draw then
//! fetches:
//!
//! - **each setter at each stride** (`vertex-stride-<setter>`, `-misaligned`, `-static`): the
//!   strides that are multiples of the attribute's four bytes (0, the attribute's own size, and
//!   two past it), the strides that are not (1 and 2, below the attribute's size, and 6, past it),
//!   and `MTLAttributeStrideStatic` itself. Each of those three classes is a case of its own, so a
//!   side that refuses one class still compares the other two;
//! - **the same strides through a state made for indirect command buffers**
//!   (`vertex-stride-pulled`), every class in one case: the one change is
//!   `supportIndirectCommandBuffers`, which Metal answers for a direct draw as it answers for any
//!   other state;
//! - **a plain bind of a dynamic layout** (`vertex-stride-plain-binds`): what a draw fetches where
//!   the slot was bound by `setVertexBuffer:offset:atIndex:` before any stride, and after a stride
//!   by `setVertexBufferOffset:atIndex:`, `setVertexBuffer:offset:atIndex:` (the same buffer and
//!   another), `setVertexBytes:length:atIndex:` and `setVertexBuffers:offsets:withRange:`;
//! - **the stride setters against a layout of a fixed stride** (`vertex-stride-fixed-layout`):
//!   whether the bound stride or the descriptor's reaches the fetch.
//!
//! The offset setter's rows bind the buffer at [`PRIOR_STRIDE`] first, so each later call has a
//! stride to replace, and move the bind offset to [`MOVED_OFFSET`], so its rows also say whether
//! the offset the same call carried reached the fetch.
//!
//! # How a case is read
//!
//! The fixture's `icb_render_stride_template` writes `(v, vid)` at `out[vid]`, and the attribute
//! buffer holds `0x10 + e` as a 32-bit word at element `e`, so each draw's segment names the
//! elements its stride fetched (a stride that is not a multiple of four reads bytes of two words).
//! Each row is one draw of [`VERTICES`] points into its own segment of `out`, which is made
//! holding `UNWRITTEN` with a guard past the last segment, and read whole.
//!
//! # Safety
//!
//! Rasterization is disabled and each draw is four points of a loop-free vertex function, so
//! nothing is rasterized and nothing loops. Every fetch of a stride below `MTLAttributeStrideStatic`
//! lies inside the attribute buffer, from the furthest bind offset a row states
//! (`every_fetch_but_the_constants_lies_inside_the_attributes`); the constant's fetches past the
//! first lie past it, the measurement `attribute-stride-vertex-buffer` took on this chip already.
//! Every write lies inside `out` (`every_write_lies_inside_out`).

use super::indirect_commands::{
    first_refused_piece, fixture_inputs, program_node, shaders_of, UNWRITTEN,
};
use crate::case::{call, made, Abort, Case, Failure, Handle, Input, MetalSource, Side};
use crate::compute_pass::ATTRIBUTE_STRIDE_STATIC;
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::render::{
    RenderPass, RenderPipelineSpec, RenderStep, RenderWork, StageFunction, VertexAttribute,
    VertexBufferLayout, VertexLayout,
};
use crate::transcript::{ByteLayout, Element, Node, Observed, Sites};
use metal2vulkan::metal::{PrimitiveType, VertexFormat};

/// The owned fixture: a rasterization-disabled vertex function that fetches one `uint`
/// `[[stage_in]]` attribute and writes it with its vertex id.
const FIXTURE: &str = "icb_render_stride_template";

/// The vertex buffer index the function's `out` is bound at, which no layout reads.
const OUT_INDEX: u32 = 0;

/// The vertex buffer index the attribute's layout reads.
const ATTRIBUTES_INDEX: u32 = 1;

/// The words the attribute buffer holds.
const ELEMENTS: u32 = 64;

/// Vertices each draw fetches.
const VERTICES: u32 = 4;

/// Bytes one draw's segment of `out` holds: a `uint2` a vertex.
const SEGMENT_BYTES: u64 = VERTICES as u64 * 8;

/// Bytes of `out` past the last segment, so a draw that wrote past its own shows.
const GUARD_BYTES: u64 = 32;

/// The strides that are multiples of the attribute's four bytes: 0, its own size, and two past it.
const ALIGNED: [u64; 4] = [0, 4, 8, 12];

/// The strides that are not: two below the attribute's size, one past it.
const MISALIGNED: [u64; 3] = [1, 2, 6];

/// The constant the header names for a binding no dynamic layout reads.
const STATIC: [u64; 1] = [ATTRIBUTE_STRIDE_STATIC];

/// Every stride of the three classes, which `vertex-stride-pulled` sweeps in one case.
const EVERY: [u64; 8] = [0, 1, 2, 4, 6, 8, 12, ATTRIBUTE_STRIDE_STATIC];

/// The stride the offset setter's rows bind the buffer at before each call.
const PRIOR_STRIDE: u64 = 8;

/// The bind offset the offset setter's rows move the buffer to: element 1.
const MOVED_OFFSET: u64 = 4;

/// The fixed stride of `vertex-stride-fixed-layout`'s layout.
const FIXED_STRIDE: u32 = 8;

/// One `UInt` attribute at offset 0 of buffer [`ATTRIBUTES_INDEX`].
const ATTRIBUTES: [VertexAttribute; 1] = [VertexAttribute {
    index: 0,
    format: VertexFormat::UInt,
    offset: 0,
    buffer: ATTRIBUTES_INDEX,
}];
const DYNAMIC_LAYOUTS: [VertexBufferLayout; 1] =
    [VertexBufferLayout::dynamic_stride(ATTRIBUTES_INDEX)];
const FIXED_LAYOUTS: [VertexBufferLayout; 1] = [VertexBufferLayout::per_vertex(
    ATTRIBUTES_INDEX,
    FIXED_STRIDE,
)];

/// The attribute buffer's bytes: `0x10 + e` at element `e`.
fn attribute_bytes() -> Vec<u8> {
    (0..ELEMENTS)
        .flat_map(|e| (0x10 + e).to_le_bytes())
        .collect()
}

/// Which setter a row binds the attributes with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Setter {
    /// `setVertexBuffer:offset:attributeStride:atIndex:`.
    Buffer,
    /// `setVertexBuffers:offsets:attributeStrides:withRange:`, `out` at its own index with
    /// `MTLAttributeStrideStatic` in the same call.
    Buffers,
    /// `setVertexBufferOffset:attributeStride:atIndex:`, after a bind at [`PRIOR_STRIDE`].
    BufferOffset,
    /// `setVertexBytes:length:attributeStride:atIndex:`.
    Bytes,
}

impl Setter {
    const ALL: [Setter; 4] = [
        Setter::Buffer,
        Setter::Buffers,
        Setter::BufferOffset,
        Setter::Bytes,
    ];

    /// The case of the setter over `class`.
    const fn name(self, class: Class) -> &'static str {
        match (self, class) {
            (Setter::Buffer, Class::Aligned) => "vertex-stride-buffer",
            (Setter::Buffer, Class::Misaligned) => "vertex-stride-buffer-misaligned",
            (Setter::Buffer, Class::Static) => "vertex-stride-buffer-static",
            (Setter::Buffers, Class::Aligned) => "vertex-stride-buffers",
            (Setter::Buffers, Class::Misaligned) => "vertex-stride-buffers-misaligned",
            (Setter::Buffers, Class::Static) => "vertex-stride-buffers-static",
            (Setter::BufferOffset, Class::Aligned) => "vertex-stride-buffer-offset",
            (Setter::BufferOffset, Class::Misaligned) => "vertex-stride-buffer-offset-misaligned",
            (Setter::BufferOffset, Class::Static) => "vertex-stride-buffer-offset-static",
            (Setter::Bytes, Class::Aligned) => "vertex-stride-bytes",
            (Setter::Bytes, Class::Misaligned) => "vertex-stride-bytes-misaligned",
            (Setter::Bytes, Class::Static) => "vertex-stride-bytes-static",
        }
    }

    /// The steps of a row that binds the attributes at `stride` into segment `at` of `out`.
    fn steps(self, attributes: Handle, out: Handle, at: u64, stride: u64) -> Vec<RenderStep> {
        let segment = at * SEGMENT_BYTES;
        let out_step = RenderStep::VertexBuffer {
            buffer: out,
            offset: segment,
            index: OUT_INDEX,
        };
        match self {
            Setter::Buffer => vec![
                out_step,
                RenderStep::VertexBufferWithStride {
                    buffer: attributes,
                    offset: 0,
                    stride,
                    index: ATTRIBUTES_INDEX,
                },
            ],
            Setter::Buffers => vec![RenderStep::VertexBuffersWithStrides {
                buffers: vec![
                    (out, segment, ATTRIBUTE_STRIDE_STATIC),
                    (attributes, 0, stride),
                ],
                first: OUT_INDEX,
            }],
            Setter::BufferOffset => vec![
                out_step,
                RenderStep::VertexBufferWithStride {
                    buffer: attributes,
                    offset: 0,
                    stride: PRIOR_STRIDE,
                    index: ATTRIBUTES_INDEX,
                },
                RenderStep::VertexBufferOffsetWithStride {
                    offset: MOVED_OFFSET,
                    stride,
                    index: ATTRIBUTES_INDEX,
                },
            ],
            Setter::Bytes => vec![
                out_step,
                RenderStep::VertexBytesWithStride {
                    bytes: attribute_bytes(),
                    stride,
                    index: ATTRIBUTES_INDEX,
                },
            ],
        }
    }
}

/// A class of strides, each a case of its own for every setter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    /// [`ALIGNED`].
    Aligned,
    /// [`MISALIGNED`].
    Misaligned,
    /// [`STATIC`].
    Static,
}

impl Class {
    const ALL: [Class; 3] = [Class::Aligned, Class::Misaligned, Class::Static];

    /// The strides of the class.
    const fn strides(self) -> &'static [u64] {
        match self {
            Class::Aligned => &ALIGNED,
            Class::Misaligned => &MISALIGNED,
            Class::Static => &STATIC,
        }
    }
}

/// The draw every row ends with.
const fn draw() -> RenderStep {
    RenderStep::Draw {
        primitive: PrimitiveType::Point,
        first: 0,
        count: VERTICES,
        instances: 1,
    }
}

/// What a row of `vertex-stride-plain-binds` does before its draw, on the dynamic layout. The rows
/// run in this order in one encoder, so [`Plain::Fresh`] reaches a slot no stride was ever bound
/// at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Plain {
    /// `setVertexBuffer:offset:atIndex:` before any stride.
    Fresh,
    /// A bind at [`PRIOR_STRIDE`]: the control.
    Strided,
    /// A bind at [`PRIOR_STRIDE`], then `setVertexBufferOffset:atIndex:` to [`MOVED_OFFSET`].
    OffsetAfterStride,
    /// A bind at [`PRIOR_STRIDE`], then `setVertexBuffer:offset:atIndex:` of the same buffer at
    /// [`MOVED_OFFSET`].
    SameBufferAfterStride,
    /// A bind at [`PRIOR_STRIDE`], then `setVertexBuffer:offset:atIndex:` of the second copy of the
    /// attributes.
    OtherBufferAfterStride,
    /// A bind at [`PRIOR_STRIDE`], then `setVertexBytes:length:atIndex:` of the attributes.
    BytesAfterStride,
    /// A bind at [`PRIOR_STRIDE`], then `setVertexBuffers:offsets:withRange:` of `out` and the
    /// attributes.
    RangeAfterStride,
}

impl Plain {
    const ALL: [Plain; 7] = [
        Plain::Fresh,
        Plain::Strided,
        Plain::OffsetAfterStride,
        Plain::SameBufferAfterStride,
        Plain::OtherBufferAfterStride,
        Plain::BytesAfterStride,
        Plain::RangeAfterStride,
    ];

    /// The row's steps into segment `at` of `out`, `second` the second copy of the attributes.
    fn steps(self, [attributes, second, out]: [Handle; 3], at: u64) -> Vec<RenderStep> {
        let segment = at * SEGMENT_BYTES;
        let mut steps = vec![RenderStep::VertexBuffer {
            buffer: out,
            offset: segment,
            index: OUT_INDEX,
        }];
        let strided = RenderStep::VertexBufferWithStride {
            buffer: attributes,
            offset: 0,
            stride: PRIOR_STRIDE,
            index: ATTRIBUTES_INDEX,
        };
        let plain = |buffer, offset| RenderStep::VertexBuffer {
            buffer,
            offset,
            index: ATTRIBUTES_INDEX,
        };
        match self {
            Plain::Fresh => steps.push(plain(attributes, 0)),
            Plain::Strided => steps.push(strided),
            Plain::OffsetAfterStride => steps.extend([
                strided,
                RenderStep::VertexBufferOffset {
                    offset: MOVED_OFFSET,
                    index: ATTRIBUTES_INDEX,
                },
            ]),
            Plain::SameBufferAfterStride => {
                steps.extend([strided, plain(attributes, MOVED_OFFSET)]);
            }
            Plain::OtherBufferAfterStride => steps.extend([strided, plain(second, 0)]),
            Plain::BytesAfterStride => steps.extend([
                strided,
                RenderStep::VertexBytes {
                    bytes: attribute_bytes(),
                    index: ATTRIBUTES_INDEX,
                },
            ]),
            Plain::RangeAfterStride => steps.extend([
                strided,
                RenderStep::VertexBuffers {
                    buffers: vec![(out, segment), (attributes, 0)],
                    first: OUT_INDEX,
                },
            ]),
        }
        steps
    }
}

/// What a row of `vertex-stride-fixed-layout` binds the attributes with, against a layout of
/// [`FIXED_STRIDE`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fixed {
    /// `setVertexBuffer:offset:atIndex:`: the control.
    Plain,
    /// `setVertexBuffer:offset:attributeStride:atIndex:` at this stride.
    Buffer(u64),
    /// `setVertexBuffers:offsets:attributeStrides:withRange:`, the attributes at this stride.
    Buffers(u64),
    /// A plain bind, then `setVertexBufferOffset:attributeStride:atIndex:` to [`MOVED_OFFSET`] at
    /// this stride.
    BufferOffset(u64),
    /// `setVertexBytes:length:attributeStride:atIndex:` at this stride.
    Bytes(u64),
}

impl Fixed {
    const ALL: [Fixed; 7] = [
        Fixed::Plain,
        Fixed::Buffer(4),
        Fixed::Buffer(0),
        Fixed::Buffer(ATTRIBUTE_STRIDE_STATIC),
        Fixed::Buffers(12),
        Fixed::BufferOffset(4),
        Fixed::Bytes(4),
    ];

    /// The row's steps into segment `at` of `out`.
    fn steps(self, attributes: Handle, out: Handle, at: u64) -> Vec<RenderStep> {
        let plain = RenderStep::VertexBuffer {
            buffer: attributes,
            offset: 0,
            index: ATTRIBUTES_INDEX,
        };
        match self {
            Fixed::Plain => {
                let mut steps = Setter::Buffer.steps(attributes, out, at, 0);
                steps[1] = plain;
                steps
            }
            Fixed::Buffer(stride) => Setter::Buffer.steps(attributes, out, at, stride),
            Fixed::Buffers(stride) => Setter::Buffers.steps(attributes, out, at, stride),
            Fixed::BufferOffset(stride) => {
                let mut steps = Setter::BufferOffset.steps(attributes, out, at, stride);
                steps[1] = plain;
                steps
            }
            Fixed::Bytes(stride) => Setter::Bytes.steps(attributes, out, at, stride),
        }
    }
}

/// What a case binds and draws.
#[derive(Clone, Copy, Debug)]
enum Rows {
    /// One setter over one class of strides, through the plain state or, where `pulled`, a state
    /// made for indirect command buffers.
    Strides {
        setter: Setter,
        strides: &'static [u64],
        pulled: bool,
    },
    /// The plain binds of a dynamic layout.
    Plain,
    /// The stride setters against a layout of a fixed stride.
    Fixed,
}

impl Rows {
    /// Rows a case draws, one segment each.
    fn count(self) -> usize {
        match self {
            Rows::Strides { strides, .. } => strides.len(),
            Rows::Plain => Plain::ALL.len(),
            Rows::Fixed => Fixed::ALL.len(),
        }
    }

    /// Bytes `out` holds: a segment a row, and the guard.
    fn out_bytes(self) -> u64 {
        self.count() as u64 * SEGMENT_BYTES + GUARD_BYTES
    }

    /// The pipeline: the fixture's vertex function, rasterization disabled, under the dynamic
    /// layout or, for [`Rows::Fixed`], the fixed one.
    fn pipeline_spec(self) -> RenderPipelineSpec<'static> {
        let mut spec = RenderPipelineSpec::of(StageFunction::named(FIXTURE), None, &[]);
        spec.rasterization = false;
        let layouts: &'static [VertexBufferLayout] = match self {
            Rows::Fixed => &FIXED_LAYOUTS,
            _ => &DYNAMIC_LAYOUTS,
        };
        spec.vertex_layout = Some(VertexLayout::new(&ATTRIBUTES, layouts));
        spec.support_indirect_command_buffers = matches!(self, Rows::Strides { pulled: true, .. });
        spec
    }

    /// Whether the case binds a second copy of the attributes.
    fn second(self) -> bool {
        matches!(self, Rows::Plain)
    }

    /// The pass: no attachment at a 1 by 1 extent, the pipeline, and per row its binds and a draw
    /// into its segment. `buffers` are the attributes, their second copy (where
    /// [`second`](Self::second)) and `out`.
    fn pass(self, pipeline: Handle, [attributes, second, out]: [Handle; 3]) -> RenderPass {
        let mut steps = vec![RenderStep::Pipeline(pipeline)];
        for at in 0..self.count() {
            let at_u = at as u64;
            steps.extend(match self {
                Rows::Strides {
                    setter, strides, ..
                } => setter.steps(attributes, out, at_u, strides[at]),
                Rows::Plain => Plain::ALL[at].steps([attributes, second, out], at_u),
                Rows::Fixed => Fixed::ALL[at].steps(attributes, out, at_u),
            });
            steps.push(draw());
        }
        RenderPass::sized([1, 1]).drawing(steps)
    }
}

/// A case of the family.
pub struct VertexStrideBinds {
    name: &'static str,
    rows: Rows,
}

impl Case for VertexStrideBinds {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        shaders_of(FIXTURE, FIXTURE)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = fixture_inputs(FIXTURE)?;
        inputs.push(Input::bytes(
            "render-pipeline",
            &self.rows.pipeline_spec().words(),
        ));
        inputs.push(Input::bytes("buffer:attributes", &attribute_bytes()));
        let mut handles = [Handle(1), Handle(1), Handle(2)];
        if self.rows.second() {
            inputs.push(Input::bytes("buffer:attributes-second", &attribute_bytes()));
            handles[1] = Handle(2);
            handles[2] = Handle(3);
        }
        inputs.push(Input::bytes(
            "buffer:out",
            &vec![UNWRITTEN; self.rows.out_bytes() as usize],
        ));
        inputs.push(Input::bytes(
            "pass",
            &self.rows.pass(Handle(0), handles).words(),
        ));
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let loaded = Fixture::new(FIXTURE).loaded().map_err(|why| Abort {
            at: "library".to_owned(),
            failure: Failure::named("FixtureNotRead", why),
        })?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        let pipeline = made(
            sites,
            "pipeline",
            side.render_pipeline(library, &self.rows.pipeline_spec()),
        )?;
        let attributes = made(sites, "buffer:attributes", side.buffer(&attribute_bytes()))?;
        let second = match self.rows.second() {
            true => made(
                sites,
                "buffer:attributes-second",
                side.buffer(&attribute_bytes()),
            )?,
            false => attributes,
        };
        let out_bytes = self.rows.out_bytes();
        let out = made(
            sites,
            "buffer:out",
            side.buffer(&vec![UNWRITTEN; out_bytes as usize]),
        )?;
        let work = vec![RenderWork::Pass(
            self.rows.pass(pipeline, [attributes, second, out]),
        )];
        let outcome = call(sites, "render", side.render(&work), |outcome| {
            outcome.status.clone()
        })?;
        sites.push(program_node(&work, &outcome));
        if let Some((at, failure)) = first_refused_piece(&work, &outcome) {
            return Err(Abort { at, failure });
        }
        let read = side
            .read_buffer(out, 0, out_bytes as usize)
            .map_err(|failure| Abort {
                at: "out".to_owned(),
                failure,
            })?;
        sites.push(Node::leaf(
            "out",
            Observed::bytes(read, ByteLayout::buffer(0, out_bytes, Element::U32)),
        ));
        Ok(())
    }
}

/// The family's cases: each setter over each class of strides, the pulled state over every
/// stride, the plain binds, and the fixed layout.
pub fn all() -> Vec<Box<dyn Case>> {
    let mut cases: Vec<Box<dyn Case>> = Vec::new();
    for setter in Setter::ALL {
        for class in Class::ALL {
            cases.push(Box::new(VertexStrideBinds {
                name: setter.name(class),
                rows: Rows::Strides {
                    setter,
                    strides: class.strides(),
                    pulled: false,
                },
            }));
        }
    }
    cases.push(Box::new(VertexStrideBinds {
        name: "vertex-stride-pulled",
        rows: Rows::Strides {
            setter: Setter::Buffer,
            strides: &EVERY,
            pulled: true,
        },
    }));
    cases.push(Box::new(VertexStrideBinds {
        name: "vertex-stride-plain-binds",
        rows: Rows::Plain,
    }));
    cases.push(Box::new(VertexStrideBinds {
        name: "vertex-stride-fixed-layout",
        rows: Rows::Fixed,
    }));
    cases
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every row's draw writes its own segment and nothing past `out`'s guard: vertex `v` of row
    /// `at` writes the eight bytes at `at · SEGMENT_BYTES + 8 v`.
    #[test]
    fn every_write_lies_inside_out() {
        for rows in [Rows::Plain, Rows::Fixed] {
            for at in 0..rows.count() as u64 {
                let last = at * SEGMENT_BYTES + 8 * u64::from(VERTICES - 1) + 8;
                assert!(
                    last + GUARD_BYTES <= rows.out_bytes(),
                    "row {at} ends at {last}"
                );
            }
        }
    }

    /// The furthest byte any stride below the constant reads lies inside the attribute buffer,
    /// from the furthest bind offset a row states.
    #[test]
    fn every_fetch_but_the_constants_lies_inside_the_attributes() {
        let bytes = u64::from(ELEMENTS) * 4;
        let strides = ALIGNED.iter().chain(&MISALIGNED).copied();
        let widest = strides
            .chain([PRIOR_STRIDE, u64::from(FIXED_STRIDE), 12])
            .max()
            .expect("strides");
        let reach = MOVED_OFFSET + u64::from(VERTICES - 1) * widest + 4;
        assert!(reach <= bytes, "{reach} past {bytes}");
    }

    /// The names are the family's own, each once.
    #[test]
    fn every_case_is_named_once() {
        let names: Vec<&str> = all().iter().map(|case| case.name()).collect();
        let mut sorted = names.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), names.len(), "{names:?}");
        assert!(names.iter().all(|name| name.starts_with("vertex-stride-")));
    }
}
