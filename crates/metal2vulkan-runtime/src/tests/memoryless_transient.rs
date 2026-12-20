//! Unit tests for transient `StorageMode::Memoryless` attachment eligibility and memory masks.

use super::listed_tests::profile;
use super::{
    checked, choose_lazily_allocated_memory_type, form, lazily_allocated_memory_types,
    transient_usage_candidates,
};
use crate::{
    PixelFormat as PF, StorageMode as S, TextureDescriptor, TextureSwizzle, TextureType as TT,
    TextureUsage as TU,
};
use ash::vk;

fn valid_transient_image_usage(usage: vk::ImageUsageFlags) -> bool {
    use vk::ImageUsageFlags as U;
    let allowed = U::COLOR_ATTACHMENT | U::DEPTH_STENCIL_ATTACHMENT | U::INPUT_ATTACHMENT;
    let attachments = usage & !U::TRANSIENT_ATTACHMENT;
    usage.contains(U::TRANSIENT_ATTACHMENT)
        && !attachments.is_empty()
        && (attachments & !allowed).is_empty()
}

fn memory_props(flags: &[vk::MemoryPropertyFlags]) -> vk::PhysicalDeviceMemoryProperties {
    let mut props = vk::PhysicalDeviceMemoryProperties {
        memory_type_count: flags.len() as u32,
        ..Default::default()
    };
    for (dst, &f) in props.memory_types.iter_mut().zip(flags) {
        dst.property_flags = f;
    }
    props
}

#[test]
fn transient_usage_and_candidates_enforce_vuid_and_backing_guards() {
    use vk::{ImageLayout as L, ImageUsageFlags as U};
    let (ca, ds) = (U::COLOR_ATTACHMENT, U::DEPTH_STENCIL_ATTACHMENT);
    let (inp, tr) = (U::INPUT_ATTACHMENT, U::TRANSIENT_ATTACHMENT);
    let lp = U::ATTACHMENT_FEEDBACK_LOOP_EXT;
    let ok = [ca | tr, ca | inp | tr, ds | tr, ds | inp | tr, inp | tr];
    assert!(ok.into_iter().all(valid_transient_image_usage));
    assert!([U::empty(), ca, tr]
        .into_iter()
        .all(|u| !valid_transient_image_usage(u)));
    for b in [U::TRANSFER_SRC, U::TRANSFER_DST, U::SAMPLED, U::STORAGE, lp] {
        assert!(!valid_transient_image_usage(ca | tr | b));
        assert!(!valid_transient_image_usage(ds | tr | b));
    }

    let (_, dev) = profile("lavapipe");
    let lazy = 1u32 << 2;
    let cands = |d: &TextureDescriptor, lz, reads| {
        let (_, u) = checked(d).expect("valid descriptor");
        let mut p = form(&dev, d, u).expect("planned format");
        p.attachment_reads = p.reads_attachments();
        let out = transient_usage_candidates(d, u, lz, reads, &p);
        for (usage, _) in out.into_iter().flatten() {
            assert!(valid_transient_image_usage(usage));
        }
        out
    };
    let c = |d: &TextureDescriptor, reads| cands(d, lazy, reads);
    let none = |d: &TextureDescriptor| assert!(c(d, (false, false)) == [None, None]);
    let mk = |ty, pf, samples| {
        let mut d = TextureDescriptor::new(ty, pf, 64, 64);
        d.sample_count = samples;
        d.storage_mode = S::Memoryless;
        d.usage = TU::RENDER_TARGET;
        d
    };
    let color = mk(TT::Type2D, PF::RGBA16Float, 1);
    let (co, ci, ao) = (ca | tr, ca | tr | inp, L::ATTACHMENT_OPTIMAL);
    // Without the feedback loop, colour targets take input attachment usage in GENERAL layout.
    assert!(c(&color, (false, false)) == [Some((ci, L::GENERAL)), None]);
    // With the feedback loop alone, colour targets with attachment reads stay pooled.
    assert!(c(&color, (true, false)) == [None, None]);
    // With coherent tile-image colour reads, single-sample 2D colour targets take transient backing.
    assert!(c(&color, (true, true)) == [Some((co, ao)), None]);
    assert!(cands(&color, 0, (false, false)) == [None, None]);

    let msaa = mk(TT::Type2DMultisample, PF::BGRA8UnormSRGB, 4);
    assert!(c(&msaa, (false, false))[0].is_some_and(|(u, _)| valid_transient_image_usage(u)));
    assert!(c(&msaa, (true, true)) == [None, None]);

    let depth = mk(TT::Type2D, PF::Depth32FloatStencil8, 1);
    for feedback_loop in [false, true] {
        assert!(c(&depth, (feedback_loop, false)) == [Some((ds | tr, ao)), None]);
    }
    for storage_mode in [S::Private, S::Shared, S::Managed] {
        none(&TextureDescriptor {
            storage_mode,
            ..color
        });
    }
    let (rt, sr) = (TU::RENDER_TARGET, TU::SHADER_READ);
    let (sw, pv) = (TU::SHADER_WRITE, TU::PIXEL_FORMAT_VIEW);
    for usage in [TU::empty(), rt | sr, rt | sw, rt | pv] {
        none(&TextureDescriptor { usage, ..color });
    }
    let mut swizzled = color;
    swizzled.swizzle.red = TextureSwizzle::Blue;
    none(&swizzled);
    for pixel_format in [PF::RGB10A82PXR10, PF::BGRA10XR, PF::BGR10XR] {
        none(&TextureDescriptor {
            pixel_format,
            ..color
        });
    }
}

#[test]
fn lazy_memory_mask_enforces_selection() {
    use vk::MemoryPropertyFlags as M;
    let (dl, hv, hc) = (M::DEVICE_LOCAL, M::HOST_VISIBLE, M::HOST_COHERENT);
    let (lz, pr) = (M::LAZILY_ALLOCATED, M::PROTECTED);
    let pick_lazy = choose_lazily_allocated_memory_type;
    assert_eq!(
        lazily_allocated_memory_types(&memory_props(&[dl, hv | hc])),
        0
    );
    assert_eq!(pick_lazy(0b11, 0, 0b01), None);

    let mixed = memory_props(&[dl, lz | hv, lz, dl | lz, dl | lz | pr]);
    let (lazy_mask, local) = (lazily_allocated_memory_types(&mixed), 0b11001);
    assert_eq!(lazy_mask, (1 << 2) | (1 << 3));
    assert_eq!(pick_lazy(0b01101, lazy_mask, local), Some(3));
    assert_eq!(pick_lazy(0b00101, lazy_mask, local), Some(2));
    assert_eq!(pick_lazy(0b00001, lazy_mask, local), None);
}

#[test]
fn transient_oom_retries_ordinary_and_preserves_other_errors() {
    use super::{try_transient_then_ordinary, OverCause, Unmade};
    use crate::{Error, Limit};
    use vk::Result as R;

    let vk_err = |call, result| Error::Vulkan { call, result };
    let mut called = 0;
    let ok = try_transient_then_ordinary(
        || Ok("transient"),
        || {
            called += 1;
            Ok("ordinary")
        },
    );
    assert!(matches!(ok, Ok(("transient", true))) && called == 0);

    // Unfit memory types and OOM across create, allocate, or bind all fall back to pooled.
    for err in [
        Unmade::Unfit(OverCause::ImageMemory),
        Unmade::Failed(vk_err("vkCreateImage", R::ERROR_OUT_OF_DEVICE_MEMORY)),
        Unmade::Failed(vk_err("vkCreateImage", R::ERROR_OUT_OF_HOST_MEMORY)),
        Unmade::Failed(vk_err("vkBindImageMemory", R::ERROR_OUT_OF_DEVICE_MEMORY)),
        Unmade::Failed(vk_err("vkBindImageMemory", R::ERROR_OUT_OF_HOST_MEMORY)),
        Unmade::Failed(Error::out_of_device_memory()),
        Unmade::Failed(Error::Limit(Limit::MemoryAllocations { max: 64 })),
    ] {
        let mut retried = 0;
        let res = try_transient_then_ordinary(
            || Err(err),
            || {
                retried += 1;
                Ok("pooled")
            },
        );
        assert!(matches!(res, Ok(("pooled", false))) && retried == 1);
    }

    let mut retried = 0;
    let bind_oom = vk_err("vkBindImageMemory", R::ERROR_OUT_OF_DEVICE_MEMORY);
    let both: Result<(&str, bool), Unmade> = try_transient_then_ordinary(
        || Err(Unmade::Failed(bind_oom)),
        || {
            retried += 1;
            Err(Unmade::Failed(Error::out_of_device_memory()))
        },
    );
    assert_eq!(retried, 1);
    assert!(matches!(both, Err(Unmade::Failed(ref e)) if e.is_out_of_device_memory()));

    // Unrelated Vulkan and device errors skip the fallback retry and surface directly.
    for (err, want) in [
        (
            vk_err("vkCreateImage", R::ERROR_DEVICE_LOST),
            Some(("vkCreateImage", R::ERROR_DEVICE_LOST)),
        ),
        (
            vk_err("vkBindImageMemory", R::ERROR_UNKNOWN),
            Some(("vkBindImageMemory", R::ERROR_UNKNOWN)),
        ),
        (Error::Quiesced, None),
    ] {
        let mut retried = 0;
        let res: Result<(&str, bool), Unmade> = try_transient_then_ordinary(
            || Err(Unmade::Failed(err)),
            || {
                retried += 1;
                Ok("pooled")
            },
        );
        assert_eq!(retried, 0);
        let got = match res {
            Err(Unmade::Failed(Error::Vulkan { call, result })) => Some((call, result)),
            Err(Unmade::Failed(Error::Quiesced)) => None,
            _ => panic!("unexpected result for non-OOM error"),
        };
        assert_eq!(got, want);
    }
}
