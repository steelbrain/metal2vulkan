//! `Device::texture_copy_cause`, the answer whether a texture over a buffer lies in place, asked
//! before the buffer's memory is imported, under a device cfg, on every device of the cfg's kind
//! and, on an integrated or CPU one, through its two-copy view too. A table of pixel formats,
//! usages, sizes and pitches, each at several places in host memory: the answer before the import
//! is the one `Buffer::texture_copy_cause` gives over the import, and the form
//! `Buffer::new_texture_in_place` then makes or the cause it refuses for, a refused descriptor's
//! error among them. The asking makes no texture and counts no copy. The answers depend on what
//! the call's doc comment says: a shape is refused for its pitch at every place or at none; for its
//! reach at each place with a height of rows or more after it or at none of those; and two places
//! whose offsets of buffer and texture add up to the same answer the same. On a discrete or virtual
//! device and through the two-copy view every row the call answers is `OverCause::HostMemory`; on
//! lavapipe rows lie in place and rows are refused for the pitch, the reach and the alignment.
//! Refused lengths and ranges take the error of the import or of the buffer. For a surface of 111 x
//! 126 `BGRA8Unorm` texels and for widths of 64 to 1,024 it prints the answer, the images the
//! asking made and what it took.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::counters::OverCause;
    use crate::tests::command::on_device::each_device_in_both_forms;
    use crate::tests::import::on_device::{free, host_memory, releasing, wait_until};
    use crate::tests::labels::Label;
    use crate::{
        BlockId, Device, Error, PixelFormat, PlannedBuffer, PlannedMemory, Refusal,
        TextureDescriptor, TextureType, TextureUsage,
    };
    use std::collections::BTreeMap;
    use std::sync::atomic::Ordering;
    use std::time::Instant;

    /// A texture's descriptor and the pitch of its rows.
    #[derive(Clone, Copy, Debug)]
    struct Shape {
        format: PixelFormat,
        texel: u64,
        usage: TextureUsage,
        width: u32,
        height: u32,
        bytes_per_row: u64,
    }

    impl Shape {
        fn descriptor(&self) -> TextureDescriptor {
            let (width, height) = (self.width, self.height);
            let mut d = TextureDescriptor::new(TextureType::Type2D, self.format, width, height);
            d.usage = self.usage;
            d
        }

        /// The bytes from its first texel to its last.
        fn texels(&self) -> u64 {
            u64::from(self.height - 1) * self.bytes_per_row + u64::from(self.width) * self.texel
        }

        /// Its height of rows.
        fn rows(&self) -> u64 {
            u64::from(self.height) * self.bytes_per_row
        }
    }

    /// A place of a shape's bytes: its buffer's offset in the import, its offset in the buffer, and
    /// the buffer's bytes from there.
    #[derive(Clone, Copy, Debug)]
    struct Place {
        buffer: u64,
        offset: u64,
        rest: u64,
    }

    /// The places of [`places`] whose buffer holds a height of rows or more from the texture's
    /// first texel.
    const WHOLE: std::ops::Range<usize> = 1..6;
    /// The places of [`places`] whose two offsets add up to the same.
    const SAME: [usize; 2] = [3, 4];

    /// The places `shape` is asked at: at the import's first byte, its buffer ending at its last
    /// texel; there, its buffer of its height of rows; there, of 64 KiB more; 256 bytes in, by the
    /// buffer's offset and by the texture's; and 8 bytes in.
    fn places(shape: &Shape) -> [Place; 6] {
        let at = |buffer, offset, rest| Place {
            buffer,
            offset,
            rest,
        };
        let rows = shape.rows();
        [
            at(0, 0, shape.texels()),
            at(0, 0, rows),
            at(0, 0, rows + 65_536),
            at(256, 0, rows),
            at(0, 256, rows),
            at(8, 0, rows),
        ]
    }

    /// The table's shapes.
    fn shapes() -> Vec<Shape> {
        let formats = [
            (PixelFormat::BGRA8Unorm, 4),
            (PixelFormat::BGRA8UnormSRGB, 4),
            (PixelFormat::R8Unorm, 1),
            (PixelFormat::RGB10A2Unorm, 4),
            (PixelFormat::RGBA16Float, 8),
        ];
        let read = TextureUsage::SHADER_READ;
        let target = TextureUsage::RENDER_TARGET;
        let usages = [
            read,
            target,
            read | target,
            read | target | TextureUsage::PIXEL_FORMAT_VIEW,
            read | TextureUsage::SHADER_WRITE,
            TextureUsage::UNKNOWN,
        ];
        let sizes = [(111, 126), (64, 64), (100, 30), (256, 33), (1024, 16)];
        let mut shapes = Vec::new();
        for (format, texel) in formats {
            for usage in usages {
                for (width, height) in sizes {
                    let row = u64::from(width) * texel;
                    let mut pitches = vec![
                        row.next_multiple_of(8),
                        row.next_multiple_of(64),
                        row.next_multiple_of(256),
                        row.next_multiple_of(256) + 256,
                    ];
                    pitches.dedup();
                    shapes.extend(pitches.into_iter().map(|bytes_per_row| Shape {
                        format,
                        texel,
                        usage,
                        width,
                        height,
                        bytes_per_row,
                    }));
                }
            }
        }
        shapes
    }

    /// An answer, or a refusal's error, as compared.
    fn said(answer: &Result<Option<OverCause>, Error>) -> String {
        format!("{answer:?}")
    }

    /// The buffer of `place` in an import of `len` bytes.
    fn planned(len: u64, place: &Place) -> PlannedBuffer {
        PlannedBuffer {
            memory: PlannedMemory::HostMemory { len },
            offset: place.buffer,
            length: place.offset + place.rest,
        }
    }

    /// The answer over the import `block` for `shape` at `place`: `Buffer::texture_copy_cause`'s,
    /// and the one `Buffer::new_texture_in_place` acts on.
    fn over_import(
        device: &Device,
        block: BlockId,
        shape: &Shape,
        place: &Place,
    ) -> [Result<Option<OverCause>, Error>; 2] {
        let length = place.offset + place.rest;
        let buffer = (device.new_buffer(block, place.buffer, length, None)).expect("a buffer");
        let d = shape.descriptor();
        let asked = buffer.texture_copy_cause(&d, place.offset, shape.bytes_per_row);
        let made = match buffer.new_texture_in_place(&d, None, place.offset, shape.bytes_per_row) {
            Ok(_) => Ok(None),
            Err(Error::Refused(Refusal::TextureNotInPlace { cause })) => Ok(Some(cause)),
            Err(error) => Err(error),
        };
        [asked, made]
    }

    /// Imports `len` bytes of host memory, runs `body` over the import and gives it back.
    fn with_import(
        name: &str,
        device: &Device,
        (len, alignment): (u64, u64),
        body: impl FnOnce(BlockId),
    ) {
        let (pointer, mapping) = host_memory(len, alignment);
        let (release, released) = releasing();
        // SAFETY: the memory is the test's, allocated until it frees it after the import's release.
        let (import, _) = unsafe { device.import_host_memory(pointer, len, release) }
            .unwrap_or_else(|error| panic!("{name}: an import of {len} bytes: {error}"));
        body(import.id);
        drop(import);
        wait_until(device, "the release", || released.load(Ordering::SeqCst));
        free(mapping);
    }

    /// The answers of one shape at its places depend on what the call's doc comment says.
    fn hold_what_each_cause_depends_on(name: &str, shape: &Shape, answers: &[String]) {
        let is = |cause: OverCause| {
            let cause = said(&Ok(Some(cause)));
            move |answer: &String| *answer == cause
        };
        let all_or_none = |cause: OverCause, answers: &[String]| {
            let holds = answers.iter().filter(|answer| is(cause)(answer)).count();
            assert!(
                holds == 0 || holds == answers.len(),
                "{name}: {shape:?}: {cause:?} at some of the places it does not depend on: \
                 {answers:?}"
            );
        };
        all_or_none(OverCause::Pitch, answers);
        all_or_none(OverCause::RenderReach, &answers[WHOLE]);
        let [by_buffer, by_texture] = SAME;
        assert_eq!(
            answers[by_buffer], answers[by_texture],
            "{name}: {shape:?}: two places of one sum"
        );
    }

    /// The refusals of a length no import has and of a range no buffer has are the import's and the
    /// buffer's.
    fn refuses_as_the_makes_do(name: &str, device: &Device, alignment: u64) {
        let shape = Shape {
            format: PixelFormat::BGRA8Unorm,
            texel: 4,
            usage: TextureUsage::SHADER_READ,
            width: 16,
            height: 4,
            bytes_per_row: 256,
        };
        let d = shape.descriptor();
        let ask = |len, offset, length| {
            let buffer = PlannedBuffer {
                memory: PlannedMemory::HostMemory { len },
                offset,
                length,
            };
            let refused = device.texture_copy_cause(buffer, &d, 0, 256);
            format!("{:?}", refused.expect_err("a refusal"))
        };
        let (pointer, mapping) = host_memory(2 * alignment, alignment);
        for len in [0, alignment + 1, u64::MAX / alignment * alignment] {
            // SAFETY: refused for its length, before the pointer is read.
            let import = unsafe { device.import_host_memory(pointer, len, None) };
            let refused = import.map(|_| ()).expect_err("a refusal");
            assert_eq!(ask(len, 0, 1024), format!("{refused:?}"), "{name}: {len}");
        }
        free(mapping);
        with_import(name, device, (alignment, alignment), |block| {
            for (offset, length) in [(0, 0), (0, alignment + 1), (alignment, 4), (u64::MAX, 4)] {
                let refused = (device.new_buffer(block, offset, length, None)).map(|_| ());
                let refused = refused.expect_err("a refusal");
                assert_eq!(
                    ask(alignment, offset, length),
                    format!("{refused:?}"),
                    "{name}: {length} bytes at {offset}"
                );
            }
        });
    }

    /// Prints what the asking costs for `BGRA8Unorm` surfaces: the answer, the images it made and
    /// the fastest and the median of its times.
    fn print_costs(name: &str, device: &Device, alignment: u64) {
        let read = TextureUsage::SHADER_READ;
        let target = TextureUsage::RENDER_TARGET;
        let height = 126;
        for width in [111, 64, 128, 256, 512, 1024] {
            for usage in [read, read | target, target] {
                let row = u64::from(width) * 4;
                let mut pitches = [64, 256].map(|to| row.next_multiple_of(to)).to_vec();
                pitches.dedup();
                for bytes_per_row in pitches {
                    let shape = Shape {
                        format: PixelFormat::BGRA8Unorm,
                        texel: 4,
                        usage,
                        width,
                        height,
                        bytes_per_row,
                    };
                    let place = places(&shape)[1];
                    let len = place.rest.next_multiple_of(alignment);
                    let d = shape.descriptor();
                    let made = || device.core().stands.fit_images.load(Ordering::Relaxed);
                    let before = made();
                    let mut answer = None;
                    let mut times: Vec<u128> = (0..32)
                        .map(|_| {
                            let start = Instant::now();
                            let buffer = planned(len, &place);
                            let asked =
                                device.texture_copy_cause(buffer, &d, 0, shape.bytes_per_row);
                            let took = start.elapsed().as_nanos();
                            answer = asked.unwrap_or_else(|error| panic!("{name}: {error}"));
                            took
                        })
                        .collect();
                    times.sort_unstable();
                    let images = (made() - before) / 32;
                    match answer {
                        None => assert!((1..=3).contains(&images), "{name}: {shape:?}: {images}"),
                        Some(OverCause::HostMemory) => {
                            assert_eq!(images, 0, "{name}: {shape:?}");
                        }
                        Some(_) => assert!(images <= 3, "{name}: {shape:?}: {images}"),
                    }
                    println!(
                        "planned copy cause: {name}: BGRA8Unorm {width}x{height} {usage:?}, rows \
                         {} apart: {}, {images} images, {} ns the fastest, {} ns the median",
                        shape.bytes_per_row,
                        answer.map_or("in place".into(), |cause| format!("{cause:?}")),
                        times[0],
                        times[16],
                    );
                }
            }
        }
    }

    #[test]
    fn every_device_answers_before_the_import_what_it_answers_over_it() {
        each_device_in_both_forms(Label::PlannedCopyCause, |name, _, device| {
            let shapes = shapes();
            let Some(&(_, alignment)) = device.core().imports.host.as_ref() else {
                let place = places(&shapes[0])[0];
                let d = shapes[0].descriptor();
                let refused = device.texture_copy_cause(planned(65_536, &place), &d, 0, 512);
                assert!(
                    matches!(refused, Err(Error::Limit(crate::Limit::NoImport { .. }))),
                    "{name}: {refused:?}"
                );
                println!("planned copy cause: {name}: imports no host memory");
                return;
            };
            // Asked first, with nothing imported.
            let counters = device.counters();
            let still = || (counters.gauges().textures, counters.metrics().over_copies);
            let before = still();
            let mut by_len: BTreeMap<u64, Vec<(Shape, Place, String)>> = BTreeMap::new();
            let mut counts: BTreeMap<String, u32> = BTreeMap::new();
            for shape in &shapes {
                let d = shape.descriptor();
                let mut answers = Vec::new();
                for place in places(shape) {
                    let len =
                        (place.buffer + place.offset + place.rest).next_multiple_of(alignment);
                    let answer = said(&device.texture_copy_cause(
                        planned(len, &place),
                        &d,
                        place.offset,
                        shape.bytes_per_row,
                    ));
                    *counts.entry(answer.clone()).or_default() += 1;
                    answers.push(answer.clone());
                    by_len.entry(len).or_default().push((*shape, place, answer));
                }
                hold_what_each_cause_depends_on(name, shape, &answers);
            }
            assert_eq!(
                still(),
                before,
                "{name}: the asking makes no texture and counts no copy"
            );
            // Each over a real import of its length.
            for (len, rows) in by_len {
                with_import(name, &device, (len, alignment), |block| {
                    for (shape, place, answer) in rows {
                        let [asked, made] = over_import(&device, block, &shape, &place);
                        assert_eq!(
                            answer,
                            said(&asked),
                            "{name}: {shape:?} at {place:?} of {len} bytes: before the import and \
                             over it"
                        );
                        assert_eq!(
                            answer,
                            said(&made),
                            "{name}: {shape:?} at {place:?} of {len} bytes: before the import and \
                             the make in place"
                        );
                    }
                });
            }
            println!("planned copy cause: {name}: {counts:?}");
            let host = said(&Ok(Some(OverCause::HostMemory)));
            if !device.has_unified_memory() {
                assert!(
                    counts.contains_key(&host)
                        && (counts.keys())
                            .all(|answer| *answer == host || answer.starts_with("Err")),
                    "{name}: {counts:?}"
                );
            } else if cfg!(m2v_cpu_icd) {
                for answer in [
                    None,
                    Some(OverCause::Pitch),
                    Some(OverCause::RenderReach),
                    Some(OverCause::Alignment),
                ] {
                    let answer = said(&Ok(answer));
                    assert!(counts.contains_key(&answer), "{name}: {answer}: {counts:?}");
                }
            }
            refuses_as_the_makes_do(name, &device, alignment);
            print_costs(name, &device, alignment);
        });
    }
}
