//! A pipeline's make on the driver's side, without a device: each `vkCreateComputePipelines` or
//! `vkCreateGraphicsPipelines` call adds its time to the total and keeps the longest, and its
//! creation feedback counts a pipeline cache hit or miss where the driver marked it valid, and
//! nothing where the driver left it invalid or the call made no pipeline. The slowest calls are
//! kept a row each, with what the pipeline was made from and who waited for it.

use crate::counters::{Counters, Origin, CREATIONS_KEPT, OWN, SLOW_PIPELINES};
use crate::{PipelinePart, PixelFormat, SlowPipeline};
use ash::vk::PipelineCreationFeedbackFlags as Flags;

/// One driver call of a pipeline of `origin`, from `began` for `nanos`, none other running.
fn made(counters: &Counters, origin: &Origin, (began, nanos): (u64, u64), flags: Flags) {
    let in_flight = counters.pipeline_creation_begins();
    counters.pipeline_creation(origin, (began, nanos, in_flight), flags, None);
}

/// One colour, whose format is one of two by `hash`.
fn colors(hash: u8) -> [Option<PixelFormat>; 8] {
    let format = match hash % 2 {
        0 => PixelFormat::BGRA8Unorm,
        _ => PixelFormat::RGBA16Float,
    };
    [Some(format), None, None, None, None, None, None, None]
}

/// What a pipeline whose first function's hash is all `hash` is made from.
fn origin(hash: u8) -> Origin {
    Origin {
        functions: [Some([hash; 32]), None, None],
        colors: colors(hash),
        nanos: u64::from(hash),
        ..Origin::unnamed()
    }
}

/// The hashes of the rows' first functions and the rows' driver times.
fn rows(counters: &Counters) -> Vec<(u8, u64)> {
    (counters.slow_pipelines().iter())
        .map(|row| {
            let hash = row.functions[0].map_or(0, |hash| hash[0]);
            assert_eq!(row.content_nanos, u64::from(hash), "one call's row");
            assert_eq!(row.color_formats, colors(hash), "one call's row");
            (hash, row.driver_nanos)
        })
        .collect()
}

/// The longest of several calls is kept beside their total, whatever their order, a call that
/// made no pipeline included.
#[test]
fn the_longest_of_several_pipeline_creations_is_kept_beside_their_total() {
    let counters = Counters::new();
    for nanos in [3_000, 11_000, 5_000, 7_000] {
        made(&counters, &OWN, (0, nanos), Flags::VALID);
    }
    made(&counters, &OWN, (0, 2_000), Flags::empty());
    let m = counters.metrics();
    assert_eq!(
        (m.pipeline_creation_nanos, m.pipeline_creation_max_nanos),
        (28_000, 11_000)
    );
}

/// A call's feedback counts a cache hit where the driver marked it valid and found the pipeline in
/// the cache, a miss where it marked it valid without that, a base pipeline's acceleration aside,
/// and nothing where it left it invalid (a cache-hit bit without the valid bit among them, which
/// Vulkan forbids a driver to set) or the call made no pipeline (empty flags).
#[test]
fn a_creation_s_valid_feedback_counts_a_cache_hit_or_a_miss() {
    let counters = Counters::new();
    let hit = Flags::VALID | Flags::APPLICATION_PIPELINE_CACHE_HIT;
    for flags in [
        hit,
        hit | Flags::BASE_PIPELINE_ACCELERATION,
        Flags::VALID,
        Flags::VALID | Flags::BASE_PIPELINE_ACCELERATION,
        Flags::VALID,
        Flags::empty(),
        Flags::APPLICATION_PIPELINE_CACHE_HIT,
    ] {
        made(&counters, &OWN, (0, 1_000), flags);
    }
    let m = counters.metrics();
    assert_eq!((m.pipeline_cache_hits, m.pipeline_cache_misses), (2, 3));
    assert_eq!(m.pipeline_creation_nanos, 7_000);
}

/// Eight rows are kept, the slowest first, each with its own functions: a ninth call slower than
/// the shortest pushes that one out, and one no longer than it is not kept.
#[test]
fn a_ninth_slower_pipeline_pushes_out_the_fastest_kept() {
    let counters = Counters::new();
    assert_eq!(counters.slow_pipelines(), [], "none made");
    for (hash, nanos) in (1..).zip([300, 100, 800, 500, 200, 700, 400, 600]) {
        made(&counters, &origin(hash), (0, nanos), Flags::VALID);
    }
    let eight = [
        (3, 800),
        (6, 700),
        (8, 600),
        (4, 500),
        (7, 400),
        (1, 300),
        (5, 200),
        (2, 100),
    ];
    assert_eq!(rows(&counters), eight);
    for nanos in [50, 100] {
        made(&counters, &origin(9), (0, nanos), Flags::VALID);
        assert_eq!(rows(&counters), eight, "a call of {nanos}, no longer");
    }
    made(&counters, &origin(10), (0, 450), Flags::VALID);
    let mut nine = eight.to_vec();
    nine.pop();
    nine.insert(4, (10, 450));
    assert_eq!(rows(&counters), nine, "the one of 100 left");
    // The shortest row is now the one of 200: a call between the two is not kept.
    made(&counters, &origin(11), (0, 150), Flags::VALID);
    assert_eq!(rows(&counters), nine);
    assert_eq!(rows(&counters).len(), SLOW_PIPELINES);
    assert_eq!(counters.metrics().pipeline_creation_max_nanos, 800);
}

/// A row says how many other calls the driver was running when its own began: calls that ended
/// before are none of them.
#[test]
fn a_slow_pipeline_s_row_counts_the_calls_already_in_flight() {
    let counters = Counters::new();
    let first = counters.pipeline_creation_begins();
    let second = counters.pipeline_creation_begins();
    counters.pipeline_creation(&origin(2), (10, 20, second), Flags::VALID, None);
    let third = counters.pipeline_creation_begins();
    counters.pipeline_creation(&origin(3), (40, 10, third), Flags::VALID, None);
    counters.pipeline_creation(&origin(1), (0, 100, first), Flags::VALID, None);
    made(&counters, &origin(4), (200, 5), Flags::VALID);
    let flights: Vec<_> = (counters.slow_pipelines().iter())
        .map(|row| (row.content_nanos, row.began, row.in_flight))
        .collect();
    assert_eq!(flights, [(1, 0, 0), (2, 10, 1), (3, 40, 1), (4, 200, 0)]);
}

/// A row holds the driver's word on its cache: a hit, a miss, and none where it left the feedback
/// invalid, a hit bit without the valid bit among them, or the call made no pipeline.
#[test]
fn a_slow_pipeline_s_row_holds_the_driver_s_word_on_its_cache() {
    let counters = Counters::new();
    let hit = Flags::APPLICATION_PIPELINE_CACHE_HIT;
    for (nanos, flags) in [
        (40, Flags::VALID | hit),
        (30, Flags::VALID),
        (20, Flags::empty()),
        (10, hit),
    ] {
        made(&counters, &origin(1), (0, nanos), flags);
    }
    let hits: Vec<_> = (counters.slow_pipelines().iter())
        .map(|row| row.cache_hit)
        .collect();
    assert_eq!(hits, [Some(true), Some(false), None, None]);
}

/// A first-use wait marks the rows of its own content's calls alone, each with how much of the wait
/// the call was, the longest of several waits kept.
#[test]
fn a_first_use_wait_marks_the_calls_it_waited_for() {
    let counters = Counters::new();
    // One content's two calls after each other, a third before the wait, and another content's.
    made(&counters, &origin(1), (100, 50), Flags::VALID);
    made(&counters, &origin(1), (150, 30), Flags::VALID);
    made(&counters, &origin(1), (10, 40), Flags::VALID);
    made(&counters, &origin(2), (100, 60), Flags::VALID);
    let waits = || -> Vec<(u64, u64)> {
        (counters.slow_pipelines().iter())
            .map(|row: &SlowPipeline| (row.driver_nanos, row.first_use_wait_nanos))
            .collect()
    };
    assert_eq!(waits(), [(60, 0), (50, 0), (40, 0), (30, 0)], "no wait");
    counters.pipeline_waited(&origin(1), 120, 185);
    assert_eq!(waits(), [(60, 0), (50, 30), (40, 0), (30, 30)]);
    counters.pipeline_waited(&origin(1), 140, 185);
    assert_eq!(waits(), [(60, 0), (50, 30), (40, 0), (30, 30)], "shorter");
}

/// A content keeps the calls that made its pipelines, for a loss to name: the last
/// [`CREATIONS_KEPT`], in order, each with whether the cache answered it and its thread. A call
/// that made nothing is none of them.
#[test]
fn a_content_keeps_the_last_calls_that_made_its_pipelines() {
    let (counters, content) = (Counters::new(), Origin::unnamed());
    let hit = Flags::VALID | Flags::APPLICATION_PIPELINE_CACHE_HIT;
    let calls = CREATIONS_KEPT as u64 + 4;
    for n in 0..calls {
        let in_flight = counters.pipeline_creation_begins();
        let (flags, part) = match n % 2 {
            0 => (Flags::VALID, PipelinePart::Library),
            _ => (hit, PipelinePart::Link),
        };
        counters.pipeline_creation(&content, (n, 7, in_flight), flags, Some(part));
    }
    made(&counters, &content, (calls, 7), Flags::empty());
    let kept = content.creations();
    assert_eq!(
        kept.iter().map(|call| call.began).collect::<Vec<_>>(),
        (4..calls).collect::<Vec<_>>()
    );
    let thread = std::thread::current().name().map(str::to_owned);
    for call in kept {
        let link = call.began % 2 == 1;
        let part = match link {
            true => PipelinePart::Link,
            false => PipelinePart::Library,
        };
        assert_eq!((call.part, call.cache_hit), (part, Some(link)));
        assert_eq!((call.nanos, &call.thread), (7, &thread));
    }
}
