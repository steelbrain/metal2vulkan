//! What a kernel that traces rays is bound: acceleration structures and tables of intersection
//! functions ([`Side::acceleration_structure`](crate::case::Side::acceleration_structure),
//! [`Side::intersection_table`](crate::case::Side::intersection_table)).
//!
//! The runtime makes neither, and refuses the kernel before either is asked for.

use crate::case::Handle;

/// The triangle each instance of an instance acceleration structure holds: nine `float`s.
pub const TRIANGLE: [f32; 9] = [-1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 0.0, 1.0, 0.0];

/// An acceleration structure, built whole before the kernel runs.
#[derive(Clone, Debug, PartialEq)]
pub enum AccelerationSpec {
    /// `MTLPrimitiveAccelerationStructureDescriptor` of one geometry: these vertices, nine
    /// `float`s a triangle.
    Primitive(Vec<f32>),
    /// `MTLInstanceAccelerationStructureDescriptor` of as many instances of [`TRIANGLE`], each
    /// opaque, under the identity transform and every mask bit.
    Instances(usize),
}

/// One entry of a table of intersection functions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntersectionEntry<'a> {
    /// `setFunction:atIndex:` of a function the pipeline links, by its name.
    Function(&'a str),
    /// `setOpaqueTriangleIntersectionFunctionWithSignature:atIndex:` of the
    /// `MTLIntersectionFunctionSignature`'s raw bits.
    OpaqueTriangle(u64),
}

/// `newIntersectionFunctionTableWithDescriptor:` of a compute pipeline state: `size` entries, of
/// which `entries` are set.
#[derive(Clone, Copy, Debug)]
pub struct IntersectionTable<'a> {
    pub pipeline: Handle,
    /// The library of the functions the entries name.
    pub functions: Handle,
    pub size: usize,
    pub entries: &'a [(usize, IntersectionEntry<'a>)],
}
