//! The modules of the draw that writes one colour over a colour attachment ([`own_clear_draw`]): a
//! render pass's clear, made by its first draw.

use super::samples::{triangle, types, verified, OwnDrawModules};
use crate::device::DeviceProfile;
use crate::error::Error;
use crate::pipeline::sym::PushField;
use crate::spirv::builder::ModuleBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ir::{ExecModel, IoDir, MemAccess, Type, TypedModule};

/// What the draw of [`own_clear_draw`] takes, which is no address: the four components of the
/// colour themselves, each a 32-bit float, at offset 0 of the push range (`VkClearColorValue`'s own
/// bytes).
#[derive(Clone, Copy, Debug)]
pub struct ClearPush;

impl ClearPush {
    /// The colour's bytes.
    pub const BYTES: u32 = 16;
}

/// The modules of the draw that writes one colour over color attachment `color` of a rendering, for
/// a device of `profile`: one triangle over the viewport, its fragments' one output, at that
/// location, the pushed colour ([`ClearPush`]) as four floats, with no conversion before the
/// attachment's own. The attachment's format is no integer one.
///
/// Err: what the verifier finds the profile lacks.
pub fn own_clear_draw(color: u32, profile: &DeviceProfile) -> Result<OwnDrawModules, Error> {
    Ok(OwnDrawModules {
        vertex: verified(triangle()?, profile)?,
        fragment: verified(fragment(color)?, profile)?,
    })
}

fn fragment(color: u32) -> BResult<TypedModule> {
    let mut mb = ModuleBuilder::new();
    let t = types(&mut mb)?;
    let vec4 = mb.ty(Type::Vector {
        elem: t.f32_,
        len: 4,
    })?;
    let void = mb.ty(Type::Void)?;
    let field = mb.push_member(PushField::ArgumentTableAddress, vec4, 0)?;
    let push = mb.push_global()?;
    let out = mb.fixed_io(color, IoDir::Output, vec4, false)?;
    let mut fb = mb.function(void)?;
    let push = fb.module().global_value(push)?;
    let member = fb.u32_value(field.index)?;
    let at = fb.access_chain(push, &[member])?;
    let value = fb.load(at, MemAccess::default())?;
    let out = fb.module().global_value(out)?;
    fb.store(out, value, MemAccess::default())?;
    fb.ret(None)?;
    let f = fb.finish()?;
    mb.entry(ExecModel::Fragment, f, Vec::new())?;
    mb.finalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The draw into each attachment verifies for every committed profile, and its module is valid.
    #[test]
    fn the_draw_of_a_clear_is_valid_on_every_committed_profile() {
        let profiles = crate::spirv::testing::committed_profiles().expect("the profiles");
        assert!(!profiles.is_empty(), "no committed profile");
        for (stem, profile) in &profiles {
            for color in 0..8 {
                if let Err(e) = own_clear_draw(color, profile) {
                    panic!("{stem}, color {color}: {e}");
                }
                let module = fragment(color).expect("the fragment module");
                if let Err(e) = crate::spirv::testing::check_valid(module, profile) {
                    panic!("{stem}, color {color}: {e}");
                }
            }
        }
    }
}
