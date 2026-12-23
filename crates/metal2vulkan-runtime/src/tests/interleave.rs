//! MSL 4.1's `interleave` and `deinterleave` under a device cfg on every device of the cfg's kind:
//! the owned fixture `interleave_bits` joins and takes apart pairs of words at 8, 16 and 32 bits,
//! and each answer is the shading language's definition, computed here: the first operand's bits at
//! the even places. An Apple M3 Max under macOS 27.0.1 makes no pipeline of either function, so no
//! recording of Metal's answers holds them.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, finished};
    use crate::tests::draw::on_device::{library, Buffers};
    use crate::tests::labels::Label;
    use crate::{ComputePipelineDescriptor, DispatchType, FunctionDescriptor, StageSource};
    use metal2vulkan_devtools::engine_dir;

    /// The words a thread writes: two `uint4`s.
    const WORDS: usize = 8;

    /// The pairs of words the threads read: every single bit of either word, runs of ones, and
    /// words of a hash.
    fn pairs() -> Vec<[u32; 2]> {
        let mut pairs: Vec<[u32; 2]> = (0..32)
            .flat_map(|bit| [[1 << bit, 0], [0, 1 << bit]])
            .collect();
        pairs.extend([
            [0, 0],
            [u32::MAX, 0],
            [0, u32::MAX],
            [u32::MAX, u32::MAX],
            [0x0f0f_0f0f, 0xf0f0_f0f0],
            [0x0000_ffff, 0xffff_0000],
        ]);
        let mut hash = 0x9e37_79b9u32;
        let mut next = || {
            hash = hash.wrapping_mul(0x0019_660d).wrapping_add(0x3c6e_f35f);
            hash
        };
        pairs.extend((0..58).map(|_| [next(), next()]));
        pairs
    }

    /// The bits of `even` and `odd`, `width` of each, in turn from the lowest.
    fn joined(even: u32, odd: u32, width: u32) -> u64 {
        (0..width).fold(0, |all, bit| {
            let of = |word: u32| u64::from(word >> bit & 1);
            all | of(even) << (2 * bit) | of(odd) << (2 * bit + 1)
        })
    }

    /// Every other bit of `word`, from bit `first`, `width` of them.
    fn apart(word: u64, first: u32, width: u32) -> u32 {
        (0..width).fold(0, |all, bit| {
            all | ((word >> (2 * bit + first) & 1) as u32) << bit
        })
    }

    /// What the thread that reads `[x, y]` writes.
    fn answers([x, y]: [u32; 2]) -> [u32; WORDS] {
        let wide = joined(x, y, 32);
        let both = u64::from(x) | u64::from(y) << 32;
        let low = u64::from(x & 0xffff);
        [
            wide as u32,
            (wide >> 32) as u32,
            apart(both, 0, 32),
            apart(both, 1, 32),
            joined(x, y, 16) as u32,
            apart(x.into(), 0, 16) | apart(x.into(), 1, 16) << 16,
            joined(x, y, 8) as u32,
            apart(low, 0, 8) << 8 | apart(low, 1, 8) | (joined(x >> 8, y >> 8, 8) as u32) << 16,
        ]
    }

    /// Each pair joined and taken apart at each width is what the shading language says.
    #[test]
    fn every_device_interleaves_the_first_word_at_the_even_bits() {
        let Some(library) = library(&engine_dir().join("interleave_bits.ll")) else {
            return;
        };
        let pairs = pairs();
        let threads = pairs.len();
        let bytes: Vec<u8> = (pairs.iter().flatten())
            .flat_map(|word| word.to_le_bytes())
            .collect();
        each_device(Label::Interleave, |name, _, device| {
            let function = library.function("interleave_bits").expect("the kernel");
            let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(function),
            ));
            let state = device
                .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::new(&device);
            let read = buffers.of(&device, &bytes);
            let output = buffers.of(&device, &vec![0xEE; threads * WORDS * 4]);
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer
                .compute_command_encoder(DispatchType::Serial)
                .expect("an encoder");
            encoder.set_compute_pipeline_state(&state).expect("a state");
            encoder.set_buffer(Some(&read), 0, 0).expect("a buffer");
            encoder.set_buffer(Some(&output), 0, 1).expect("a buffer");
            encoder
                .dispatch_threads([threads as u32, 1, 1], [32, 1, 1])
                .unwrap_or_else(|error| panic!("{name}: the dispatch: {error}"));
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            let contents = output.contents().expect("a Shared buffer").cast::<u32>();
            let got: Vec<u32> = (0..threads * WORDS)
                // SAFETY: the word lies in the buffer, which is alive, and its work completed.
                .map(|at| unsafe { contents.as_ptr().add(at).read_volatile() })
                .collect();
            for (i, &pair) in pairs.iter().enumerate() {
                assert_eq!(
                    got[i * WORDS..(i + 1) * WORDS],
                    answers(pair),
                    "{name}: {pair:x?}"
                );
            }
            println!("{name}: {threads} pairs joined and taken apart at 8, 16 and 32 bits");
        });
    }
}
