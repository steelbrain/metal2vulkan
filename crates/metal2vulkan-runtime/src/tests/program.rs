//! What one program's objects ask of another's draws and dispatches (`crate::program`).
//!
//! - The counts: an object counts for its own program and for the device's own handle, one made
//!   through that handle for every program, made before the program or after, one of the consumer's
//!   own for none, and each falls where it rose.
//! - Under a device cfg, on every device of the cfg's kind: while one program holds a texture held
//!   in two planes, another's readers make and run no content for one; in its own program each read
//!   is Metal's, and a `finish_pipeline` makes the content it asks; a program whose states were finished
//!   while it held one goes on through that content until a `finish_pipeline` makes the plain one; one
//!   made through the device's own handle counts for every program; a state one program made reads
//!   right in another's queue; a texture taken by [`Texture::in_program`] and a view through it count
//!   for the program that took it, which reads a `GBGR422` one of the consumer's own right; textures
//!   made and dropped on one thread leave another program's draws alone; programs leave nothing
//!   behind.
//!
//! [`Texture::in_program`]: crate::Texture::in_program

use crate::counters::Counters;
use crate::program::{Lent, Lives, Program};
use std::sync::Arc;

#[test]
fn an_object_counts_for_its_program_or_for_every_one_or_for_none() {
    let counters = Counters::new();
    let everyone = Program::everyone();
    let counts = |program: &Program| {
        [
            Lives::Asking,
            Lives::TwoPlane,
            Lives::BorderSampler,
            Lives::WordBuffer,
        ]
        .map(|kind| program.live(kind))
    };
    let (early, host) = (everyone.one(), Program::host());
    early.rise(&counters, Lives::TwoPlane);
    assert_eq!(counts(&early), [1, 1, 0, 0], "its own");
    assert_eq!(counts(&everyone), [1, 1, 0, 0], "the device's own handle's");
    everyone.rise(&counters, Lives::TwoPlane);
    everyone.rise(&counters, Lives::BorderSampler);
    let late = everyone.one();
    assert_eq!(counts(&late), [1, 1, 1, 0], "what every program counts");
    assert_eq!(counts(&early), [2, 2, 1, 0], "a program made before it");
    host.rise(&counters, Lives::TwoPlane);
    host.rise(&counters, Lives::WordBuffer);
    for program in [&host, &early, &late, &everyone] {
        assert_eq!(program.live(Lives::WordBuffer), 0, "the consumer's own");
    }
    let gauges = counters.gauges();
    assert_eq!(
        (gauges.two_plane_textures, gauges.word_texture_buffers),
        (3, 1),
        "the device's gauges count each once"
    );
    everyone.fall(&counters, Lives::TwoPlane);
    everyone.fall(&counters, Lives::BorderSampler);
    assert_eq!(counts(&early), [1, 1, 0, 0]);
    assert_eq!(counts(&late), [0; 4]);
    early.fall(&counters, Lives::TwoPlane);
    assert_eq!(counts(&early), [0; 4]);
    assert_eq!(counts(&everyone), [0; 4]);
}

#[test]
fn a_texture_taken_counts_until_it_goes_or_its_program_has() {
    let everyone = Program::everyone();
    let (program, other) = (everyone.one(), everyone.one());
    let kinds = || vec![Lives::Chroma, Lives::WordBuffer];
    let counts = |program: &Program| {
        [Lives::Asking, Lives::Chroma, Lives::WordBuffer].map(|kind| program.live(kind))
    };
    let lent = Lent::new(&program, kinds()).expect("a program's");
    assert!(lent.is_to(&program) && !lent.is_to(&other) && !lent.ended());
    assert_eq!(counts(&program), [1, 1, 1]);
    assert_eq!(counts(&other), [0; 3], "another program");
    assert_eq!(counts(&everyone), [1, 1, 1], "the device's own handle's");
    drop(lent);
    assert_eq!(counts(&program), [0; 3], "the texture gone");
    assert_eq!(counts(&everyone), [0; 3]);

    let lent = Lent::new(&program, kinds()).expect("a program's");
    drop(program);
    assert!(lent.ended());
    drop(lent);
    assert_eq!(counts(&everyone), [0; 3], "its program gone first");

    let lent = Lent::new(&everyone, kinds()).expect("the device's own");
    let late = everyone.one();
    for of in [&other, &late, &everyone] {
        assert_eq!(counts(of), [1, 1, 1], "every program's");
    }
    drop(lent);
    for of in [&other, &late, &everyone] {
        assert_eq!(counts(of), [0; 3]);
    }
    assert!(Lent::new(&Program::host(), kinds()).is_none());
}

#[test]
fn a_program_gone_leaves_the_list_as_the_next_is_made() {
    let (counters, everyone) = (Counters::new(), Program::everyone());
    let held = everyone.one();
    for _ in 0..1000 {
        let program = everyone.one();
        program.rise(&counters, Lives::Coded);
        program.fall(&counters, Lives::Coded);
        assert!(everyone.listed() <= 2, "{} programs", everyone.listed());
    }
    everyone.rise(&counters, Lives::Coded);
    assert_eq!(held.live(Lives::Coded), 1, "one that lives");
    assert_eq!(Arc::strong_count(&held), 1, "the list keeps none");
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use super::*;
    use crate::tests::command::on_device::{each_device, physical_of};
    use crate::tests::extended_range::on_device::{
        filled, two_plane, two_plane_texel, Readers, LANES,
    };
    use crate::{
        Device, DeviceOptions, IndexClass, Metrics, PixelFormat, Refusal, Texture, TextureType,
    };
    use std::thread;

    const PLAIN: [f32; 4] = [1.0, 0.0, 1.0, 0.0];
    const PLAIN_TEXEL: [u8; 4] = [255, 0, 255, 0];

    /// A 4 by 4 texture held in two planes, each texel of [`LANES`], of `device`'s program.
    fn planes(name: &str, device: &Device, index: u32) -> Texture {
        two_plane(device, name, (4, 4), &[LANES; 16], index)
    }

    /// Each reader's read of `texture` on a queue of `device`'s program is `want`.
    fn reads(
        what: &str,
        (readers, device): (&Readers, &Device),
        texture: &Texture,
        want: [f32; 4],
    ) {
        for (i, got) in readers.read(what, device, texture).iter().enumerate() {
            assert!(
                (0..4).all(|c| (got[c] - want[c]).abs() <= 1.0 / 1024.0),
                "{what}: reader {i}: {got:?} for {want:?}"
            );
        }
    }

    fn finish(readers: &Readers) {
        for kernel in &readers.kernels {
            kernel.finish_pipeline().expect("finished");
        }
        for draw in &readers.draws {
            draw.finish_pipeline().expect("finished");
        }
    }

    /// Of `after` past `before`: contents for a texture held in two planes, draws and dispatches of
    /// one, translations at an encode, and runs kept with a content that asks for more than lives.
    fn since(before: &Metrics, after: &Metrics) -> [u64; 4] {
        [
            after.two_plane_contents - before.two_plane_contents,
            after.two_plane_launches - before.two_plane_launches,
            after.translations_at_encode - before.translations_at_encode,
            after.kept_asking_runs - before.kept_asking_runs,
        ]
    }

    /// Two programs, one of which holds a texture held in two planes. Two of the four readers reach
    /// their texture through a handle, two at a slot.
    #[test]
    fn a_texture_of_one_program_asks_nothing_of_anothers_readers() {
        let libraries = Readers::libraries();
        each_device(|name, _, device| {
            let _textures = device.grant_indices(IndexClass::Texture, 1, 5).unwrap();
            let _samplers = device.grant_indices(IndexClass::Sampler, 1, 2).unwrap();
            let metrics = || device.counters().metrics();
            let want = two_plane_texel(LANES, false);
            let (holder, other) = (device.for_program(), device.for_program());
            let held = planes(name, &holder, 1);

            // The other program: its states are finished and read as if nothing else lived.
            let plain = filled(name, &other, PixelFormat::RGBA8Unorm, 2, PLAIN_TEXEL);
            let before = metrics();
            let others = Readers::new(name, &other, &libraries, false);
            finish(&others);
            reads(name, (&others, &other), &plain, PLAIN);
            assert_eq!(since(&before, &metrics()), [0; 4], "{name}: another's");

            // The program that holds it: the finish makes the contents its two readers through a
            // handle run, and those at a slot make theirs as they first meet one.
            let before = metrics();
            let own = Readers::new(name, &holder, &libraries, false);
            finish(&own);
            let finished = metrics();
            assert_eq!(since(&before, &finished), [2, 0, 0, 0], "{name}: finished");
            reads(name, (&own, &holder), &held, want);
            let first = metrics();
            assert_eq!(since(&finished, &first), [2, 4, 2, 0], "{name}: its own");

            // A state of the other program's in a queue of this one.
            reads(name, (&others, &holder), &held, want);
            let shared = metrics();
            assert_eq!(since(&first, &shared)[0], 0, "{name}: contents are shared");
            reads(name, (&others, &other), &plain, PLAIN);
            assert_eq!(
                since(&shared, &metrics()),
                [0; 4],
                "{name}: the state in its own program again"
            );
        });
    }

    /// A program whose states were finished while it held such a texture goes on through their
    /// contents that ask once it is gone, and waits for nothing; a finish then ends that.
    #[test]
    fn readers_of_a_texture_now_gone_keep_their_content_until_a_finish() {
        let libraries = Readers::libraries();
        each_device(|name, _, device| {
            let _textures = device.grant_indices(IndexClass::Texture, 1, 5).unwrap();
            let _samplers = device.grant_indices(IndexClass::Sampler, 1, 2).unwrap();
            let metrics = || device.counters().metrics();
            let program = device.for_program();
            let held = planes(name, &program, 1);
            let plain = filled(name, &program, PixelFormat::RGBA8Unorm, 2, PLAIN_TEXEL);
            let readers = Readers::new(name, &program, &libraries, false);
            finish(&readers);
            drop(held);

            let before = metrics();
            reads(name, (&readers, &program), &plain, PLAIN);
            let after = metrics();
            assert_eq!(since(&before, &after), [0, 2, 0, 2], "{name}: gone");
            assert_eq!(
                after.pipelines_created, before.pipelines_created,
                "{name}: nothing made at a draw"
            );

            finish(&readers);
            let before = metrics();
            assert!(
                before.pipelines_created > after.pipelines_created,
                "{name}: the finish makes the plain pipelines"
            );
            reads(name, (&readers, &program), &plain, PLAIN);
            let after = metrics();
            assert_eq!(since(&before, &after), [0; 4], "{name}: the plain content");
            assert_eq!(
                after.pipelines_created, before.pipelines_created,
                "{name}: they were made"
            );
        });
    }

    #[test]
    fn a_texture_of_the_devices_own_handle_asks_of_every_program_and_a_hosts_of_none() {
        let libraries = Readers::libraries();
        each_device(|name, _, device| {
            let _textures = device.grant_indices(IndexClass::Texture, 1, 5).unwrap();
            let _samplers = device.grant_indices(IndexClass::Sampler, 1, 2).unwrap();
            let metrics = || device.counters().metrics();
            let want = two_plane_texel(LANES, false);
            let program = device.for_program();
            let host = planes(name, &device.for_host(), 1);
            assert_eq!(device.counters().gauges().two_plane_textures, 1, "{name}");
            let plain = filled(name, &program, PixelFormat::RGBA8Unorm, 2, PLAIN_TEXEL);
            let readers = Readers::new(name, &program, &libraries, false);
            let before = metrics();
            finish(&readers);
            reads(name, (&readers, &program), &plain, PLAIN);
            reads(name, (&readers, &device), &plain, PLAIN);
            assert_eq!(since(&before, &metrics()), [0; 4], "{name}: the host's");

            // Between two rounds of the same states, each kind of owner.
            let common = planes(name, &device, 3);
            reads(name, (&readers, &program), &common, want);
            assert_eq!(program.program().live(Lives::TwoPlane), 1, "{name}: common");
            let late = device.for_program();
            assert_eq!(late.program().live(Lives::TwoPlane), 1, "{name}: a later");
            drop(common);
            assert_eq!(program.program().live(Lives::TwoPlane), 0, "{name}: gone");
            let before = metrics();
            reads(name, (&readers, &program), &plain, PLAIN);
            assert_eq!(since(&before, &metrics()), [0; 4], "{name}: plain again");

            // A texture another program took counts for it, and so does a view it makes, until each
            // is gone: the view keeps the texture.
            let d = host.descriptor();
            let taken = host.in_program(&program).expect("of the same device");
            assert_eq!(
                program.program().live(Lives::TwoPlane),
                1,
                "{name}: a handle"
            );
            let view =
                (taken.new_texture_view(d.pixel_format, TextureType::Type2D, 0..1, 0..1, Some(4)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
            drop((host, taken));
            assert_eq!(program.program().live(Lives::TwoPlane), 2, "{name}: a view");
            assert_eq!(
                late.program().live(Lives::TwoPlane),
                0,
                "{name}: no other's"
            );
            reads(name, (&readers, &program), &view, want);
            drop(view);
            assert_eq!(
                program.program().live(Lives::TwoPlane),
                0,
                "{name}: its end"
            );
        });
    }

    /// A `GBGR422` texture of the consumer's own, of which Metal makes no view: two programs each
    /// took a handle of it, and each reads it right through that handle's resource ID and at a slot,
    /// the consumer's handle gone too. It asks nothing of a third program.
    #[test]
    fn a_four_two_two_texture_two_programs_took_reads_right_in_each() {
        let libraries = Readers::libraries();
        each_device(|name, _, device| {
            let _textures = device.grant_indices(IndexClass::Texture, 1, 2).unwrap();
            let _samplers = device.grant_indices(IndexClass::Sampler, 1, 2).unwrap();
            let live = |of: &Device| of.program().live(Lives::Chroma);
            let programs = [(); 2].map(|()| device.for_program());
            let third = device.for_program();
            // Luma 64, both chromas 192: red and blue the chromas, green the luma.
            let storage = filled(name, &device.for_host(), PixelFormat::GBGR422, 1, [64, 192]);
            let want = [192.0 / 255.0, 64.0 / 255.0, 192.0 / 255.0, 1.0];
            assert_eq!(programs.each_ref().map(live), [0; 2], "{name}: the host's");
            let taken = [0, 1, 1].map(|of: usize| {
                (storage.in_program(&programs[of]))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            });
            assert_eq!(programs.each_ref().map(live), [1; 2], "{name}: taken");

            let plain = filled(name, &third, PixelFormat::RGBA8Unorm, 2, PLAIN_TEXEL);
            let before = device.counters().metrics().chroma_launches;
            let others = Readers::new(name, &third, &libraries, false);
            finish(&others);
            reads(name, (&others, &third), &plain, PLAIN);
            let after = device.counters().metrics().chroma_launches;
            assert_eq!((live(&third), after - before), (0, 0), "{name}: a third");

            let readers = programs
                .each_ref()
                .map(|program| Readers::new(name, program, &libraries, false));
            for i in 0..2 {
                reads(name, (&readers[i], &programs[i]), &taken[i], want);
            }
            drop(storage);
            for i in 0..2 {
                reads(name, (&readers[i], &programs[i]), &taken[i], want);
            }

            assert_eq!(device.counters().gauges().chroma_textures, 1, "{name}");
            drop(taken);
            assert_eq!(programs.each_ref().map(live), [0; 2], "{name}: gone");
            assert_eq!(live(&device), 0, "{name}: gone");
            assert_eq!(device.counters().gauges().chroma_textures, 0, "{name}");
        });
    }

    #[test]
    fn a_handle_of_another_devices_program_is_refused() {
        each_device(|name, instance, device| {
            let _textures = device.grant_indices(IndexClass::Texture, 1, 1).unwrap();
            let other = Device::new(&physical_of(instance, &device), DeviceOptions::default())
                .expect("a second device");
            let texture = filled(name, &device, PixelFormat::RGBA8Unorm, 1, PLAIN_TEXEL);
            let refused = texture.in_program(&other.for_program()).err();
            assert!(
                matches!(refused, Some(crate::Error::Refused(Refusal::OtherDevice))),
                "{name}: {refused:?}"
            );
        });
    }

    /// One program makes and drops textures held in two planes on a thread of its own while
    /// another's readers read.
    #[test]
    fn textures_come_and_go_beside_another_programs_reads() {
        let libraries = Readers::libraries();
        each_device(|name, _, device| {
            let _textures = device.grant_indices(IndexClass::Texture, 1, 2).unwrap();
            let _samplers = device.grant_indices(IndexClass::Sampler, 1, 2).unwrap();
            let program = device.for_program();
            let plain = filled(name, &program, PixelFormat::RGBA8Unorm, 2, PLAIN_TEXEL);
            let readers = Readers::new(name, &program, &libraries, false);
            finish(&readers);
            let before = device.counters().metrics();
            let maker = device.for_program();
            thread::scope(|scope| {
                let making = scope.spawn(move || {
                    for _ in 0..50 {
                        drop(planes(name, &maker, 1));
                    }
                });
                while !making.is_finished() {
                    reads(name, (&readers, &program), &plain, PLAIN);
                }
                making.join().expect("the other program's thread");
            });
            let after = device.counters().metrics();
            assert_eq!(since(&before, &after), [0; 4], "{name}");
        });
    }

    /// Programs made and dropped, each with a texture that outlives its handles, leave every gauge
    /// as it was, and the device goes with its last handle, a program's here.
    #[test]
    fn a_thousand_programs_leave_nothing_behind() {
        each_device(|name, instance, device| {
            let _textures = device.grant_indices(IndexClass::Texture, 1, 1).unwrap();
            let of_kinds = || {
                let gauges = device.counters().gauges();
                (gauges.textures, gauges.two_plane_textures)
            };
            let before = of_kinds();
            for _ in 0..1000 {
                let program = device.for_program();
                let counts = Arc::clone(program.program());
                let texture = planes(name, &program, 1);
                drop(program);
                assert_eq!(counts.live(Lives::TwoPlane), 1, "{name}: outlives it");
                drop(texture);
                assert_eq!(counts.live(Lives::TwoPlane), 0, "{name}: falls");
            }
            assert_eq!(of_kinds().1, before.1, "{name}");
            let everyone = device.program();
            assert_eq!(everyone.live(Lives::Asking), 0, "{name}");
            assert!(everyone.listed() <= 2, "{name}: {}", everyone.listed());
            let last = device.for_program().for_program();
            drop((_textures, device));
            last.new_command_queue(1).expect("the device lives");
            drop(last);
            assert!(
                instance.wait_until_devices_torn_down(crate::tests::command::on_device::PATIENCE),
                "{name}: gone with its last handle, a program's"
            );
        });
    }
}
