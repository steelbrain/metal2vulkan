//! What a texture's plan asks the device, under a device cfg, on every device of the cfg's kind: a
//! descriptor made again asks the device's image format query nothing, its plan taking the answers
//! its first make asked; a pixel format's minimum linear texture alignment is planned once for
//! each usage it tries, not once for each width.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::tests::labels::Label;
    use crate::{PixelFormat, TextureDescriptor, TextureType, TextureUsage};
    use std::sync::atomic::Ordering::Relaxed;

    /// A texture of one descriptor made 100 times after its first make asks the device's image
    /// format query nothing, and each make is still one plan.
    #[test]
    fn every_device_asks_the_format_query_once_for_a_descriptor_made_again() {
        each_device(Label::TextureFactsAgain, |name, _, device| {
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 64, 64);
            d.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            let make = || {
                let texture = device.new_texture_for_views(&d);
                drop(texture.unwrap_or_else(|error| panic!("{name}: {error}")));
            };
            let core = device.core();
            let counters = device.counters();
            make();
            let asked = core.image_format_asks.load(Relaxed);
            let plans = counters.metrics().texture_plans.count;
            for _ in 0..100 {
                make();
            }
            let again = (
                core.image_format_asks.load(Relaxed) - asked,
                counters.metrics().texture_plans.count - plans,
            );
            println!(
                "{name}: 100 makes again asked {} image format queries in {} plans",
                again.0, again.1
            );
            assert_eq!(again, (0, 100), "{name}");
        });
    }

    /// One cold ask of every pixel format's minimum linear texture alignment
    /// (`Device::minimum_linear_texture_alignment`) makes at most three plans a format: one for
    /// each usage it tries, whatever the widths it lays.
    #[test]
    fn every_device_plans_a_formats_linear_alignment_once_a_usage() {
        each_device(Label::TextureFactsLinearAlignment, |name, _, device| {
            let counters = device.counters();
            let plans = || counters.metrics().texture_plans.count;
            let start = plans();
            let mut most = (0, PixelFormat::Invalid);
            for &pf in PixelFormat::ALL {
                let before = plans();
                // A format no texture is made of is refused; its plans count all the same.
                let _ = device.minimum_linear_texture_alignment(pf);
                most = most.max((plans() - before, pf));
            }
            println!(
                "{name}: one cold ask of each of {} pixel formats made {} plans, at most {} ({:?})",
                PixelFormat::ALL.len(),
                plans() - start,
                most.0,
                most.1
            );
            assert!(most.0 <= 3, "{name}: {} plans for {:?}", most.0, most.1);
        });
    }
}
