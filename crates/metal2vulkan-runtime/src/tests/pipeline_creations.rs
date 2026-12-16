//! A pipeline's make on the driver's side, without a device: each `vkCreateComputePipelines` or
//! `vkCreateGraphicsPipelines` call adds its time to the total and keeps the longest, and its
//! creation feedback counts a pipeline cache hit or miss where the driver marked it valid, and
//! nothing where the driver left it invalid or the call made no pipeline.

use crate::counters::Counters;
use ash::vk::PipelineCreationFeedbackFlags as Flags;

/// The longest of several calls is kept beside their total, whatever their order, a call that
/// made no pipeline included.
#[test]
fn the_longest_of_several_pipeline_creations_is_kept_beside_their_total() {
    let counters = Counters::new();
    for nanos in [3_000, 11_000, 5_000, 7_000] {
        counters.pipeline_creation(nanos, Flags::VALID);
    }
    counters.pipeline_creation(2_000, Flags::empty());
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
        counters.pipeline_creation(1_000, flags);
    }
    let m = counters.metrics();
    assert_eq!((m.pipeline_cache_hits, m.pipeline_cache_misses), (2, 3));
    assert_eq!(m.pipeline_creation_nanos, 7_000);
}
