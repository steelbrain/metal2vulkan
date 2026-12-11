//! Render passes into textures held as their planes (`Buffer::new_ycbcr_texture`), under a
//! device cfg, on every device of the cfg's kind: only an `RGB8_444_2P` texture renders, through
//! its image of floats, and a pass into any other is refused, whatever usage it was made with.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::tests::labels::Label;
    use crate::{
        Buffer, Device, Error, Gap, IndexClass, LoadAction, MemoryClass, PixelFormat,
        RenderPassDescriptor, StoreAction, Texture, TextureDescriptor, TextureType, TextureUsage,
        YCbCrMatrix, YCbCrPlanesGap, YCbCrRange,
    };

    /// The textures' side.
    const SIDE: u32 = 16;
    /// Each plane's rows' pitch, and the chroma plane's offset.
    const PITCH: u64 = 256;
    const CHROMA: u64 = 4096;

    /// A Shared buffer of both planes, at the start of a block of its own.
    fn surface(name: &str, device: &Device) -> Buffer {
        let len = CHROMA + PITCH * u64::from(SIDE);
        let block = (device.take_block(MemoryClass::Shared, len))
            .unwrap_or_else(|error| panic!("{name}: a block: {error}"));
        (device.new_buffer(block.id, 0, len, Some(0)))
            .unwrap_or_else(|error| panic!("{name}: a buffer: {error}"))
    }

    /// A texture of `pf` and `usage` over `surface`'s two planes at index `at`.
    fn planes(
        surface: &Buffer,
        pf: PixelFormat,
        usage: TextureUsage,
        at: u32,
    ) -> Result<Texture, Error> {
        let mut d = TextureDescriptor::new(TextureType::Type2D, pf, SIDE, SIDE);
        d.usage = usage;
        let conversion = (YCbCrRange::Full, YCbCrMatrix::Bt709);
        surface.new_ycbcr_texture(&d, Some(at), [(0, PITCH), (CHROMA, PITCH)], conversion)
    }

    /// A pass that clears `texture`, attachment 0, and stores it.
    fn cleared(texture: &Texture) -> RenderPassDescriptor {
        let mut pass = RenderPassDescriptor::default();
        let color = &mut pass.color_attachments[0];
        color.texture = Some(texture.clone());
        color.load_action = LoadAction::Clear;
        color.store_action = StoreAction::Store;
        pass
    }

    /// Whether `result` is the refusal of a texture held as its planes that renders in no pass.
    fn refused<T>(result: &Result<T, Error>) -> bool {
        matches!(
            result,
            Err(Error::Unsupported(Gap::YCbCrPlanes {
                cause: YCbCrPlanesGap::RenderTarget,
                ..
            }))
        )
    }

    /// A texture held as its planes of a format but `RGB8_444_2P` renders in no pass: made with
    /// `RenderTarget` usage it is refused at its make, and made with Metal's unknown usage, which
    /// its make takes, a pass into it is refused, as its planes take no attachment usage
    /// (`YCbCrPlanesGap::RenderTarget`), where it would render into an image without the usage.
    #[test]
    fn every_device_refuses_a_pass_into_the_planes_of_a_texture_that_does_not_render() {
        each_device(Label::YcbcrPlanesUnrendered, |name, _, device| {
            if !device.core().translator.profile().second_planes() {
                println!("{name}: no second-plane array, no texture held as its planes");
                return;
            }
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 2))
                .unwrap_or_else(|error| panic!("{name}: a grant: {error}"));
            let surface = surface(name, &device);
            let pf = PixelFormat::RGB84202P;
            let usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            let made = planes(&surface, pf, usage, first + 1);
            assert!(
                refused(&made),
                "{name}: RenderTarget usage: {:?}",
                made.err()
            );
            let texture = planes(&surface, pf, TextureUsage::empty(), first)
                .unwrap_or_else(|error| panic!("{name}: unknown usage: {error}"));
            let queue = (device.new_command_queue(4)).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let encoder = command_buffer.render_command_encoder(&cleared(&texture));
            let encoder = encoder.map(|encoder| encoder.end_encoding());
            assert!(refused(&encoder), "{name}: a pass: {:?}", encoder.err());
            println!("{name}: {pf:?} refused at the make and at a pass of unknown usage");
        });
    }
}
