//! What a texture's plan asks the device, under a device cfg, on every device of the cfg's kind: a
//! descriptor made again asks the device's image format query nothing, its plan taking the answers
//! its first make asked.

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
}
