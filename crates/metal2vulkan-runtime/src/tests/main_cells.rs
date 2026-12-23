//! A render content's main pipeline cell (`crate::render::Main`), without a device: what a state's
//! `finish_pipeline` and a draw before it do with it, a driver's create that fails after the
//! state's answer included.
//!
//! - A finish whose make fails keeps nothing. A draw then makes the pipeline itself, a first-use
//!   wait on an unfinished pipeline; where its make fails too it answers the driver's error and
//!   counts no wait, and the next draw makes it. Once made, a draw reads it and a finish makes
//!   nothing.
//! - A draw that meets a finish's make in flight makes nothing itself: it waits for that make and
//!   takes its pipeline, and a second finish meanwhile makes nothing.
//! - A draw that waits for another's make in flight, which then fails, is not left waiting: it
//!   makes the pipeline itself, and its wait is counted at its own site, as the draws of a
//!   content's other pipelines (`Cells::later` in `crate::render`) count theirs.

use crate::counters::{Counters, FirstUse, OWN};
use crate::render::{Main, WAITING};
use crate::Error;
use ash::vk;
use ash::vk::Handle;
use std::sync::mpsc;
use std::time::Duration;

/// The driver's error of a create that failed: device memory exhausted, one of the failures
/// Vulkan lets `vkCreateGraphicsPipelines` answer a valid create with.
fn failed() -> Result<vk::Pipeline, Error> {
    Err(Error::Vulkan {
        call: "vkCreateGraphicsPipelines",
        result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
    })
}

/// Whether `made` is the driver's error [`failed`] gives.
fn is_failed<T>(made: &Result<T, Error>) -> bool {
    matches!(
        made,
        Err(Error::Vulkan {
            result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
            ..
        })
    )
}

#[test]
fn a_failed_finish_keeps_nothing_and_the_first_draw_makes_the_pipeline_again() {
    let counters = Counters::new();
    let main = Main::default();
    let pipeline = vk::Pipeline::from_raw(7);
    let waits = || counters.metrics().first_use_unfinished_waits;
    assert!(is_failed(&main.make_ahead(failed)), "the finish's error");
    assert!(
        is_failed(&main.pipeline((&counters, &OWN), FirstUse::Unfinished, failed)),
        "a draw whose make fails too answers the driver's error"
    );
    assert_eq!(waits(), 0, "a draw that made nothing counts no wait");
    let made = main.pipeline((&counters, &OWN), FirstUse::Unfinished, || Ok(pipeline));
    assert_eq!(made.ok(), Some(pipeline), "the next draw makes it");
    assert_eq!(waits(), 1, "a first-use wait on an unfinished pipeline");
    let read = main.pipeline((&counters, &OWN), FirstUse::Unfinished, || {
        panic!("a made pipeline is not made again")
    });
    assert_eq!(read.ok(), Some(pipeline), "a draw reads it");
    let finish = main.make_ahead(|| panic!("a made pipeline is not made again"));
    assert_eq!(finish.ok(), Some(None), "a finish makes nothing");
    assert_eq!(waits(), 1, "a draw that read it counts no wait");
}

#[test]
fn a_draw_during_a_finish_waits_for_its_make() {
    let counters = Counters::new();
    let main = Main::default();
    let pipeline = vk::Pipeline::from_raw(9);
    let (started, start) = mpsc::channel();
    let (release, released) = mpsc::channel::<()>();
    let (main, counters) = (&main, &counters);
    std::thread::scope(|scope| {
        let finish = scope.spawn(move || {
            main.make_ahead(move || {
                started.send(()).expect("the test's channel");
                released.recv().expect("the test's channel");
                Ok(pipeline)
            })
        });
        start.recv().expect("the finish's make began");
        let draw = scope.spawn(move || {
            main.pipeline((counters, &OWN), FirstUse::Unfinished, || {
                panic!("a draw makes nothing while a finish makes it")
            })
        });
        let again = main.make_ahead(|| panic!("a second finish makes nothing meanwhile"));
        assert_eq!(again.ok(), Some(None), "a second finish");
        release.send(()).expect("the finish's make waits");
        let finished = finish.join().expect("the finish");
        assert!(matches!(finished, Ok(Some(_))), "the finish made it");
        let drawn = draw.join().expect("the draw");
        assert_eq!(
            drawn.ok(),
            Some(pipeline),
            "the draw took the finish's pipeline"
        );
    });
    assert!(
        counters.metrics().first_use_unfinished_waits <= 1,
        "a draw that met the make in flight waited once, one after it none"
    );
}

#[test]
fn a_draw_that_waited_for_a_make_that_failed_makes_the_pipeline_itself() {
    let counters = Counters::new();
    let main = Main::default();
    let pipeline = vk::Pipeline::from_raw(11);
    let (started, start) = mpsc::channel();
    let (waits, waiting) = mpsc::channel();
    let (main, counters) = (&main, &counters);
    let (first, second) = std::thread::scope(|scope| {
        let first = scope.spawn(move || {
            main.pipeline((counters, &OWN), FirstUse::Lines, || {
                started.send(()).expect("the test's channel");
                (waiting.recv_timeout(Duration::from_secs(10))).expect("the second draw waits");
                failed()
            })
        });
        start.recv().expect("the first draw's make began");
        let second = scope.spawn(move || {
            WAITING.set(Some(waits));
            let made = main.pipeline((counters, &OWN), FirstUse::Lines, || Ok(pipeline));
            WAITING.set(None);
            made
        });
        (
            first.join().expect("the first draw"),
            second.join().expect("the second draw"),
        )
    });
    assert!(is_failed(&first), "the first draw answers its make's error");
    assert_eq!(second.ok(), Some(pipeline), "the second made it itself");
    let m = counters.metrics();
    assert_eq!(
        (m.first_use_line_waits, m.first_use_unfinished_waits),
        (1, 0),
        "the second draw's wait, at its own site; the failed make's none"
    );
}

/// `Chroma` gives each function's texture slots of each kind apart, a `BGR10_XR_sRGB` one, which it
/// keeps in both masks, as neither a 4:2:2 one nor one held in two planes; and a content is made
/// for the kinds it holds, and for no other.
#[test]
fn a_slot_in_both_masks_is_of_bgr10_xr_srgb_alone() {
    use crate::kernel_map::Chroma;
    let all = Chroma {
        slots: [0b101, 0b1100],
        planes: [0b110, 0b1010],
        ..Chroma::default()
    };
    let kinds = [0, 1].map(|of| [all.pairs(of), all.second_planes(of), all.srgb(of)]);
    assert_eq!(kinds, [[0b001, 0b010, 0b100], [0b0100, 0b0010, 0b1000]]);
    for of in [0, 1] {
        let of = |mask: u128| [[mask, 0], [0, mask]][of];
        for (slots, planes, held) in [
            (1, 0, [true, false, false]),
            (0, 1, [false, true, false]),
            (1, 1, [false, false, true]),
        ] {
            let c = Chroma {
                slots: of(slots),
                planes: of(planes),
                ..Chroma::default()
            };
            assert!(c.any());
            assert_eq!([c.four_two_two(), c.two_plane(), c.xr_srgb()], held);
        }
    }
}

/// `Kinds` answers each kind of handle and each function's state as it was made of, and its handles
/// alone are those of one of no slot.
#[test]
fn kinds_hold_their_handles_beside_each_functions_state() {
    use crate::kernel_map::Kinds;
    use metal2vulkan::pipeline::{XrSrgbSamplers, XrSrgbState};
    let mut states = Vec::new();
    for bits in 0..4 {
        for samplers in [
            XrSrgbSamplers::Any,
            XrSrgbSamplers::Common,
            XrSrgbSamplers::Unfiltered,
        ] {
            let mut state = XrSrgbState::default();
            state.channels = bits & 1 != 0;
            state.one_level = bits & 2 != 0;
            state.samplers = samplers;
            states.push(state);
        }
    }
    for bits in 0..16 {
        let kind = |i: u32| bits >> i & 1 != 0;
        let kinds = Kinds::of(kind(0), kind(1), kind(2), kind(3));
        let handles = |r: Kinds| [r.pairs(), r.planes(), r.srgb(), r.padded()];
        assert_eq!(handles(kinds), [0, 1, 2, 3].map(kind));
        assert!(!kinds.samples());
        for &vertex in &states {
            for &fragment in &states {
                let sampled = kinds.sampled([vertex, fragment]);
                assert!(sampled.samples() && sampled.handles() == kinds);
                assert_eq!(handles(sampled), handles(kinds));
                assert_eq!([sampled.state(0), sampled.state(1)], [vertex, fragment]);
            }
        }
    }
}

#[test]
fn bare_vertex_reuses_untouched_lowering_only() {
    use crate::kernel_map::{Aliases, Chroma, Kinds};
    use crate::render::bare_vertex_untouched;
    use crate::texture::AliasForm;
    use metal2vulkan::metal::format::ExtendedRange;

    let clean_aliases = Aliases::default();
    let clean_chroma = Chroma::default();
    assert!(bare_vertex_untouched(0, &clean_aliases, clean_chroma));

    // Fragment-only encode-time overrides (`words` bits 32..63, `slots[1]`, `planes[1]`) leave
    // the vertex lowering untouched and still allow vertex module reuse in `bare`.
    let frag_aliases = Aliases {
        slots: [
            Vec::new(),
            vec![(2, AliasForm::Codes(ExtendedRange::Rg10X12))],
        ],
    };
    let frag_chroma = Chroma {
        slots: [0, 0b10],
        planes: [0, 0b100],
        kinds: Kinds::default().extended(true),
    };
    assert!(bare_vertex_untouched(
        1u64 << 32,
        &frag_aliases,
        frag_chroma
    ));

    // Any vertex word bit, vertex storage alias, vertex 4:2:2, two-plane or `BGR10_XR_sRGB` slot, or
    // stage-spanning handle of one forces `bare` to re-lower the vertex stage cleanly.
    assert!(!bare_vertex_untouched(1, &clean_aliases, clean_chroma));
    let vertex_aliases = Aliases {
        slots: [
            vec![(0, AliasForm::Codes(ExtendedRange::Rg10X12))],
            Vec::new(),
        ],
    };
    assert!(!bare_vertex_untouched(0, &vertex_aliases, clean_chroma));
    assert!(!bare_vertex_untouched(
        0,
        &clean_aliases,
        Chroma {
            slots: [1, 0],
            ..clean_chroma
        }
    ));
    assert!(!bare_vertex_untouched(
        0,
        &clean_aliases,
        Chroma {
            kinds: Kinds::of(true, false, false, false),
            ..clean_chroma
        }
    ));
    assert!(!bare_vertex_untouched(
        0,
        &clean_aliases,
        Chroma {
            planes: [1, 0],
            ..clean_chroma
        }
    ));
    assert!(!bare_vertex_untouched(
        0,
        &clean_aliases,
        Chroma {
            kinds: Kinds::of(false, true, false, false),
            ..clean_chroma
        }
    ));
    assert!(!bare_vertex_untouched(
        0,
        &clean_aliases,
        Chroma {
            slots: [1, 0],
            planes: [1, 0],
            ..clean_chroma
        }
    ));
    assert!(!bare_vertex_untouched(
        0,
        &clean_aliases,
        Chroma {
            kinds: Kinds::of(false, false, true, false),
            ..clean_chroma
        }
    ));
    assert!(!bare_vertex_untouched(
        0,
        &clean_aliases,
        Chroma {
            kinds: Kinds::of(false, false, false, true),
            ..clean_chroma
        }
    ));
}
