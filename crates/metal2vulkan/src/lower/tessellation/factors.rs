//! A patch's tessellation factors read from Metal's factor buffer, as the control stage
//! (`pipeline::link::tessellation::control`, whose module docs state the addressing) reads them.

use crate::pipeline::interface::PatchDomain;

/// Bytes of one patch's factors (`tessellationFactorStride`): Metal's
/// `MTLTriangleTessellationFactorsHalf` or `MTLQuadTessellationFactorsHalf`.
pub fn factor_bytes(domain: PatchDomain) -> u32 {
    match domain {
        PatchDomain::Triangle => 8,
        PatchDomain::Quad => 12,
    }
}
