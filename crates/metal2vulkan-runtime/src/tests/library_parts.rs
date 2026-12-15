//! The parts of render pipeline makes, without a device: each library made adds to its part's
//! count, time and longest alone, each library found to its part's found alone, each link's time
//! to the links' total and longest, and each render content's make to the contents'; each
//! translator call to the device's translation time, and by what it is made for to the render
//! contents' and the fragment lowerings'.

use crate::counters::{Counters, LibraryPart, TranslatorCall};

/// Each part adds to its own fields alone, the longest each one's own; the counts the device keeps
/// by kind (`libraries_made`, `pipelines_linked`) take their own calls.
#[test]
fn each_make_part_adds_to_its_own_count_and_time() {
    let counters = Counters::new();
    counters.library_made(LibraryPart::Front, 3_000);
    counters.library_made(LibraryPart::Front, 7_000);
    counters.library_found(LibraryPart::Front);
    counters.library_made(LibraryPart::Back, 11_000);
    counters.library_found(LibraryPart::Back);
    counters.library_found(LibraryPart::Back);
    counters.link(500);
    counters.link(900);
    counters.render_content_made(13_000);
    let m = counters.metrics();
    assert_eq!(
        (
            m.front_libraries_made,
            m.front_library_nanos,
            m.front_library_max_nanos,
            m.front_libraries_found
        ),
        (2, 10_000, 7_000, 1)
    );
    assert_eq!(
        (
            m.back_libraries_made,
            m.back_library_nanos,
            m.back_library_max_nanos,
            m.back_libraries_found
        ),
        (1, 11_000, 11_000, 2)
    );
    assert_eq!(
        (m.pipeline_link_nanos, m.pipeline_link_max_nanos),
        (1_400, 900)
    );
    assert_eq!(
        (
            m.render_content_makes,
            m.render_content_make_nanos,
            m.render_content_make_max_nanos
        ),
        (1, 13_000, 13_000)
    );
    assert_eq!((m.libraries_made, m.pipelines_linked), (0, 0));
}

/// A kernel's call adds to the device's translation time alone; a render content's call to the
/// render contents' time as well, and a fragment lowering to the fragment lowerings' count and
/// time besides.
#[test]
fn a_translator_call_adds_to_the_times_of_what_it_is_made_for() {
    let counters = Counters::new();
    counters.translation(2_000, TranslatorCall::Kernel);
    counters.translation(3_000, TranslatorCall::Render);
    counters.translation(5_000, TranslatorCall::FragmentLowering);
    counters.translation(7_000, TranslatorCall::FragmentLowering);
    let m = counters.metrics();
    assert_eq!(
        (m.translation_nanos, m.render_translation_nanos),
        (17_000, 15_000)
    );
    assert_eq!(
        (m.fragment_lowerings, m.fragment_lowering_nanos),
        (2, 12_000)
    );
}
