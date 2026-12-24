//! The timed parts of a texture's and an exported surface's make (`Metrics::image_creates` and
//! the others'), under a device cfg, on every device of the cfg's kind: a texture made at an index
//! is one plan, one image create of its image's bytes, one view create for its sampled view and one
//! placement of its elements; a surface of one plane made in place is its plane's image and view,
//! two plans (the surface's of the plane and the plane texture's) and no placement (the plane has
//! no index), a dma-buf's plane's image made twice. A surface of the copy form is printed.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::tests::labels::Label;
    use crate::tests::skips::skipped;
    use crate::{
        ExportHandle, IndexClass, Metrics, PixelFormat, PlaneSpec, SurfaceForm, SurfaceSpec,
        TextureDescriptor, TextureType, TextureUsage,
    };

    /// The calls and bytes each make part added from `before` to `after`, by name.
    fn added(before: &Metrics, after: &Metrics) -> [(&'static str, u64, u64); 4] {
        let parts = |m: &Metrics| {
            [
                ("image creates", m.image_creates),
                ("image view creates", m.image_view_creates),
                ("texture plans", m.texture_plans),
                ("texture elements", m.texture_elements),
            ]
        };
        let (was, now) = (parts(before), parts(after));
        std::array::from_fn(|at| {
            let ((name, was), (_, now)) = (was[at], now[at]);
            (name, now.count - was.count, now.bytes - was.bytes)
        })
    }

    #[test]
    fn every_device_times_a_textures_make_by_part() {
        each_device(Label::MakePartsTexture, |name, _, device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 64, 64);
            d.usage = TextureUsage::SHADER_READ;
            let counters = device.counters();
            let before = counters.metrics();
            let texture =
                (device.new_texture(&d, Some(1))).unwrap_or_else(|error| panic!("{name}: {error}"));
            let added = added(&before, &counters.metrics());
            let bytes = added[0].2;
            assert!(bytes >= 64 * 64 * 4, "{name}: {added:?}");
            assert_eq!(
                added,
                [
                    ("image creates", 1, bytes),
                    ("image view creates", 1, 0),
                    ("texture plans", 1, 0),
                    ("texture elements", 1, 0),
                ],
                "{name}"
            );
            drop(texture);
        });
    }

    #[test]
    fn every_device_times_an_exported_surfaces_make_by_part() {
        each_device(Label::MakePartsSurface, |name, _, device| {
            for handle in ExportHandle::ALL {
                let exports = &device.core().exports;
                if !exports.offers(handle) || (handle.foreign() && !exports.foreign) {
                    skipped(name, format_args!("{handle:?} not exported"));
                    continue;
                }
                let mut descriptor =
                    TextureDescriptor::new(TextureType::Type2D, PixelFormat::R8Unorm, 256, 64);
                descriptor.usage = TextureUsage::SHADER_READ;
                let planes = [PlaneSpec {
                    descriptor,
                    index: None,
                    rows_below: 0,
                }];
                let spec = SurfaceSpec {
                    handle,
                    pitch_multiple: 1,
                    start_multiple: 1,
                    planes: &planes,
                    modifiers: &[],
                };
                let counters = device.counters();
                let before = counters.metrics();
                let (surface, export) = (device.new_exported_surface(&spec))
                    .unwrap_or_else(|error| panic!("{name}: {handle:?}: {error}"));
                let added = added(&before, &counters.metrics());
                println!(
                    "make_parts: {name}: {handle:?}: {:?}: {added:?}",
                    export.form
                );
                if export.form != SurfaceForm::InPlace {
                    continue;
                }
                let images = 1 + u64::from(handle == ExportHandle::DmaBuf);
                let counts = added.map(|(part, count, _)| (part, count));
                assert_eq!(
                    counts,
                    [
                        ("image creates", images),
                        ("image view creates", 1),
                        ("texture plans", 2),
                        ("texture elements", 0),
                    ],
                    "{name}: {handle:?}"
                );
                drop((surface, export));
            }
        });
    }
}
