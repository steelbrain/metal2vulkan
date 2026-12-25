//! What a texture's plan asks the device (`crate::facts`), under a device cfg, on every device of
//! the cfg's kind: a descriptor made again asks the device's image format query nothing, its plan
//! taking the answers its first make asked, and a view of a class made before walks the device's
//! profile no more; the kept answers are bounded and go with the device;
//! a plan from them is the plan from answers asked now, for every pixel format of every texture
//! type and of several usages (each plan under the device cfgs is compared so, `texture::plan`);
//! and a pixel format's minimum linear texture alignment is planned once for each usage it tries,
//! not once for each width.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::{
        IndexClass, PixelFormat, TextureDescriptor, TextureSwizzle, TextureSwizzleChannels,
        TextureType, TextureUsage,
    };
    use std::sync::atomic::Ordering::Relaxed;

    /// A texture of one descriptor made 100 times after its first make asks the device's image
    /// format query nothing, and each make is still one plan.
    #[test]
    fn every_device_asks_the_format_query_once_for_a_descriptor_made_again() {
        each_device(|name, _, device| {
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
            let asked = core.stands.image_format_asks.load(Relaxed);
            let plans = counters.metrics().texture_plans.count;
            for _ in 0..100 {
                make();
            }
            let again = (
                core.stands.image_format_asks.load(Relaxed) - asked,
                counters.metrics().texture_plans.count - plans,
            );
            println!(
                "{name}: 100 makes again asked {} image format queries in {} plans",
                again.0, again.1
            );
            assert_eq!(again, (0, 100), "{name}");
        });
    }

    /// The first view of a class (its pixel format, type, usage and swizzle) walks the device's
    /// profile once, and 100 more of the class, of other levels too, walk it no more. Each view's
    /// form is compared with one made now (`texture::view_form`), so a difference panics.
    #[test]
    fn every_device_walks_the_profile_once_for_a_class_of_view() {
        each_device(|name, _, device| {
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 64, 64);
            d.usage = TextureUsage::SHADER_READ | TextureUsage::PIXEL_FORMAT_VIEW;
            d.mipmap_level_count = 3;
            let texture = device.new_texture_for_views(&d);
            let texture = texture.unwrap_or_else(|error| panic!("{name}: {error}"));
            let made = || device.core().stands.forms_made.load(Relaxed);
            const FIRST: u32 = 4096;
            (device.grant_indices(IndexClass::Texture, FIRST, 128))
                .unwrap_or_else(|error| panic!("{name}: a grant: {error}"));
            let mut index = FIRST;
            let mut view = |pf, levels| {
                let view =
                    texture.new_texture_view(pf, TextureType::Type2D, levels, 0..1, Some(index));
                index += 1;
                drop(view.unwrap_or_else(|error| panic!("{name}: {pf:?}: {error}")));
            };
            let start = made();
            view(PixelFormat::RGBA8UnormSRGB, 0..3);
            assert_eq!(made() - start, 1, "{name}: the class's first view");
            for level in 0..100 {
                view(PixelFormat::RGBA8UnormSRGB, level % 3..3);
            }
            assert_eq!(made() - start, 1, "{name}: 100 more of the class");
            view(PixelFormat::RGBA8Uint, 0..3);
            assert_eq!(made() - start, 2, "{name}: another class's first");
        });
    }

    /// Filled past capacities of two queries and two forms, the device's kept answers hold two of
    /// each, the least recently used forgotten, and `Gauges::texture_facts` counts the four; a
    /// texture whose answers were forgotten is planned from answers asked again, which take the
    /// place of others. The device's end forgets them all, which `each_device`'s check of every
    /// gauge at zero reads.
    #[test]
    fn every_device_bounds_its_kept_texture_answers() {
        each_device(|name, _, device| {
            let core = device.core();
            assert_eq!(core.facts.held(), (0, 0), "{name}: nothing planned yet");
            core.facts.set_caps(2, 2);
            let counters = device.counters();
            let make = |pf| {
                let d = TextureDescriptor::new(TextureType::Type2D, pf, 16, 16);
                let texture = device.new_texture_for_views(&d);
                drop(texture.unwrap_or_else(|error| panic!("{name}: {pf:?}: {error}")));
            };
            let formats = [
                PixelFormat::RGBA8Unorm,
                PixelFormat::R32Float,
                PixelFormat::RG16Float,
                PixelFormat::R8Unorm,
            ];
            for pf in formats {
                make(pf);
            }
            let held = || (core.facts.held(), counters.gauges().texture_facts);
            assert_eq!(held(), ((2, 2), 4), "{name}");
            let asked = core.stands.image_format_asks.load(Relaxed);
            make(formats[0]);
            assert!(
                core.stands.image_format_asks.load(Relaxed) > asked,
                "{name}: the first format's answers were forgotten and asked again"
            );
            assert_eq!(held(), ((2, 2), 4), "{name}");
            println!("{name}: past capacities of 2 and 2 the kept answers hold 2 and 2");
        });
    }

    /// Every pixel format of every texture type but a texture buffer, of each of ten usages (one
    /// of them with a swizzle), planned twice: the first plan asks, the second takes the kept
    /// answers, and each is compared field by field with a plan from answers asked now (`plan`'s
    /// comparison under the device cfgs), so a difference panics. The plans are those of the size
    /// of a heap texture of the descriptor (`Device::image_bytes`), which makes no image.
    #[test]
    fn every_device_plans_from_kept_answers_as_from_answers_asked_now() {
        each_device(|name, _, device| {
            let (read, write, render, view) = (
                TextureUsage::SHADER_READ,
                TextureUsage::SHADER_WRITE,
                TextureUsage::RENDER_TARGET,
                TextureUsage::PIXEL_FORMAT_VIEW,
            );
            let reversed = TextureSwizzleChannels {
                red: TextureSwizzle::Alpha,
                green: TextureSwizzle::Blue,
                blue: TextureSwizzle::Green,
                alpha: TextureSwizzle::Red,
            };
            let default = TextureSwizzleChannels::DEFAULT;
            let usages = [
                (TextureUsage::UNKNOWN, default),
                (read, default),
                (read, reversed),
                (write, default),
                (render, default),
                (read | render, default),
                (read | write, default),
                (read | view, default),
                (write | view, default),
                (read | write | render | view, default),
            ];
            let types = [
                TextureType::Type1D,
                TextureType::Type1DArray,
                TextureType::Type2D,
                TextureType::Type2DArray,
                TextureType::Type2DMultisample,
                TextureType::Type2DMultisampleArray,
                TextureType::Cube,
                TextureType::CubeArray,
                TextureType::Type3D,
            ];
            let (mut planned, mut refused) = (0, 0);
            for &pf in PixelFormat::ALL {
                for texture_type in types {
                    for (usage, swizzle) in usages {
                        let height = match texture_type {
                            TextureType::Type1D | TextureType::Type1DArray => 1,
                            _ => 16,
                        };
                        let mut d = TextureDescriptor::new(texture_type, pf, 16, height);
                        (d.usage, d.swizzle) = (usage, swizzle);
                        match texture_type {
                            TextureType::Type1DArray | TextureType::Type2DArray => {
                                d.array_length = 6
                            }
                            TextureType::Type2DMultisampleArray => {
                                (d.array_length, d.sample_count) = (2, 4)
                            }
                            TextureType::Type2DMultisample => d.sample_count = 4,
                            TextureType::CubeArray => d.array_length = 2,
                            TextureType::Type3D => d.depth = 4,
                            _ => {}
                        }
                        for _ in 0..2 {
                            match device.image_bytes(&d) {
                                Ok(_) => planned += 1,
                                Err(_) => refused += 1,
                            }
                        }
                    }
                }
            }
            println!(
                "{name}: {planned} plans from kept answers equal to plans from answers asked now, \
                 {refused} descriptors refused alike"
            );
            assert!(planned > 0, "{name}");
        });
    }

    /// One cold ask of every pixel format's minimum linear texture alignment
    /// (`Device::minimum_linear_texture_alignment`) makes at most three plans a format: one for
    /// each usage it tries, whatever the widths it lays. Each answer, or refusal, is the one a plan
    /// of each width reaches (`Device::linear_texture_alignment_by_width`).
    #[test]
    fn every_device_plans_a_formats_linear_alignment_once_a_usage() {
        each_device(|name, _, device| {
            let counters = device.counters();
            let plans = || counters.metrics().texture_plans.count;
            let start = plans();
            let mut most = (0, PixelFormat::Invalid);
            let mut answers = Vec::new();
            for &pf in PixelFormat::ALL {
                let before = plans();
                // A format no texture is made of is refused; its plans count all the same.
                answers.push((pf, device.minimum_linear_texture_alignment(pf).ok()));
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
            for (pf, answer) in answers {
                let by_width = device.linear_texture_alignment_by_width(pf).ok();
                assert_eq!(answer, by_width, "{name}: {pf:?}");
            }
        });
    }
}
