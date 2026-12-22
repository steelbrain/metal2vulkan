//! The dynamic state a command buffer holds: what its render encoders' draws last recorded
//! (`crate::render_encoder`). A `VkCommandBuffer` keeps its dynamic state from one rendering to the
//! next, and Metal gives each render encoder its defaults, so an encoder's first draw compares its
//! own state, and records what differs. What leaves the state undefined forgets it
//! ([`Dynamic::forget`]): a command buffer's begin, a secondary's begin and its execution
//! (`crate::command::Building::forget_bindings`), and the bind of a graphics pipeline of the
//! runtime's own, whose static state replaces it. Every render pipeline state's pipelines take
//! each of these states as dynamic (`crate::render`), or, a mesh state's, have no input assembly,
//! which leaves the topology as it was.

use crate::depth_stencil::Tests;
use ash::vk;

/// Metal's most viewports and scissor rectangles (`setViewports:count:`), which Vulkan's
/// `maxViewports` holds on every device with `multiViewport` (Floor).
pub(crate) const MAX_VIEWPORTS: usize = 16;

/// Each state last recorded, none where the command buffer holds none that is known.
#[derive(Default)]
pub(crate) struct Dynamic {
    viewports: [vk::Viewport; MAX_VIEWPORTS],
    viewport_count: usize,
    scissors: [vk::Rect2D; MAX_VIEWPORTS],
    scissor_count: usize,
    pub(crate) cull: Option<vk::CullModeFlags>,
    pub(crate) front: Option<vk::FrontFace>,
    pub(crate) tests: Option<Tests>,
    pub(crate) reference: Option<[u32; 2]>,
    /// The blend constants' bits, and the depth bias's.
    pub(crate) blend: Option<[u32; 4]>,
    pub(crate) bias: Option<[u32; 3]>,
    pub(crate) biased: Option<bool>,
    pub(crate) topology: Option<(vk::PrimitiveTopology, bool)>,
}

/// Whether `value` needs recording where `held` is what the command buffer holds; it holds
/// `value` from now.
pub(crate) fn needed<T: Copy + PartialEq>(held: &mut Option<T>, value: T) -> bool {
    if *held == Some(value) {
        return false;
    }
    *held = Some(value);
    true
}

impl Dynamic {
    /// The command buffer holds no state that is known.
    pub(crate) fn forget(&mut self) {
        let Dynamic {
            viewports: _,
            viewport_count,
            scissors: _,
            scissor_count,
            cull,
            front,
            tests,
            reference,
            blend,
            bias,
            biased,
            topology,
        } = self;
        (*viewport_count, *scissor_count) = (0, 0);
        *cull = None;
        *front = None;
        *tests = None;
        *reference = None;
        *blend = None;
        *bias = None;
        *biased = None;
        *topology = None;
    }

    /// For the device tests: how many of the ten states the command buffer holds.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn held(&self) -> usize {
        let states = [
            self.viewport_count != 0,
            self.scissor_count != 0,
            self.cull.is_some(),
            self.front.is_some(),
            self.tests.is_some(),
            self.reference.is_some(),
            self.blend.is_some(),
            self.bias.is_some(),
            self.biased.is_some(),
            self.topology.is_some(),
        ];
        states.into_iter().filter(|&held| held).count()
    }

    /// Whether `viewports`, at least one, need recording, as [`needed`].
    pub(crate) fn viewports_needed(&mut self, viewports: &[vk::Viewport]) -> bool {
        let bits = |v: &vk::Viewport| {
            [v.x, v.y, v.width, v.height, v.min_depth, v.max_depth].map(f32::to_bits)
        };
        let held = &self.viewports[..self.viewport_count];
        if held.len() == viewports.len()
            && held.iter().zip(viewports).all(|(a, b)| bits(a) == bits(b))
        {
            return false;
        }
        self.viewport_count = viewports.len();
        self.viewports[..viewports.len()].copy_from_slice(viewports);
        true
    }

    /// Whether `scissors`, at least one, need recording, as [`needed`].
    pub(crate) fn scissors_needed(&mut self, scissors: &[vk::Rect2D]) -> bool {
        if self.scissors[..self.scissor_count] == *scissors {
            return false;
        }
        self.scissor_count = scissors.len();
        self.scissors[..scissors.len()].copy_from_slice(scissors);
        true
    }
}
