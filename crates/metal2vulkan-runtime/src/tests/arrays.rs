//! Set 1's index grants, and on devices its fill.
//!
//! - A grant takes a range inside its class's (textures 1 to 65,535, samplers 1 to 3,999); index
//!   0, an empty range and one past the class's are
//!   `Limit::IndexRange`. An index granted already is `Refusal::IndicesGranted`, of any range that
//!   holds it.
//! - A texture's run of level elements is the shortest that holds its levels, and runs of mixed
//!   lengths, given back in any order, leave the elements whole.
//! - Under a device cfg, on every device of the cfg's kind, the device writes every element of
//!   set 1 its default at creation, and holds two `VkSampler`s for it; grants work through the
//!   device; `Device::new`, and making and destroying a second set 1, are timed and reported,
//!   and the second set's two samplers are gone after it; every device supports both of the
//!   runtime's set layouts, which `Device::new` asks before it makes them; and the arrays fill
//!   past their capacity: every index of each class takes an object, the samplers' through one
//!   grant and the textures' through one for a texture of shader-write usage and one for views
//!   of it at every other index, and objects dropped one at a time give their index to the next,
//!   more than 4,000 sampler states and 65,536 textures in all, the descriptor-slot gauge
//!   counting each index once and back to zero after them.
//! - No such call leaves a view the last write of an image array, on every device of the cfg's
//!   kind, and one function makes every such call once the sets are made.
//! - On every device of the cfg's kind whose limits hold the second-plane array, the device
//!   supports set 2's layout, makes no set 2 with itself (the gauge reads 0), makes it once
//!   where asked, again asked hands back the same set (the gauge reads 1), and none is left once
//!   the device drops; set 2's pool and set are measured, device and host bytes, and reported.

use crate::arrays::{Grants, LevelRuns, STORAGE_NULL};
use crate::error::{Error, Limit, Refusal};
use crate::IndexClass;

/// The refusal of `result`.
fn refusal<T: std::fmt::Debug>(result: Result<T, Error>) -> Refusal {
    match result {
        Err(Error::Refused(refusal)) => refusal,
        other => panic!("not a refusal: {other:?}"),
    }
}

/// The limit of `result`.
fn limit<T: std::fmt::Debug>(result: Result<T, Error>) -> Limit {
    match result {
        Err(Error::Limit(limit)) => limit,
        other => panic!("not a limit: {other:?}"),
    }
}

/// Each class's range, and a grant at either end of it.
#[test]
fn a_grant_takes_a_range_inside_its_class() {
    for (class, first, end) in [
        (IndexClass::Texture, 1, 65_536),
        (IndexClass::Sampler, 1, 4000),
    ] {
        assert_eq!(class.range(), first..end, "{class:?}");
        let mut grants = Grants::new();
        let whole = grants
            .grant(class, first, end - first)
            .unwrap_or_else(|error| panic!("{class:?}: {error}"));
        assert_eq!(
            (whole.class, whole.first, whole.count),
            (class, first, end - first)
        );
        for (first, count) in [(0, 1), (first - 1, 2), (end - 1, 2), (end, 1), (first, 0)] {
            assert_eq!(
                limit(grants.grant(class, first, count)),
                Limit::IndexRange {
                    class,
                    first,
                    count
                },
                "{class:?} {first} {count}"
            );
        }
        assert_eq!(
            limit(grants.grant(class, u32::MAX, 2)),
            Limit::IndexRange {
                class,
                first: u32::MAX,
                count: 2
            }
        );
    }
}

/// An index has one grant; the classes are apart.
#[test]
fn an_index_has_one_grant_at_a_time() {
    let mut grants = Grants::new();
    let class = IndexClass::Sampler;
    grants.grant(class, 10, 5).expect("the grant");
    for (first, count, index) in [(10, 5, 10), (14, 3, 14), (8, 3, 10)] {
        assert_eq!(
            refusal(grants.grant(class, first, count)),
            Refusal::IndicesGranted { class, index },
            "{first} {count}"
        );
    }
    // The same numbers of another class are free.
    grants
        .grant(IndexClass::Texture, 10, 5)
        .expect("another class's grant");
    grants.grant(class, 15, 1).expect("the next index");
}

/// How many textures of a level count hold runs at once, no run meets another or holds the null
/// element of a texture of fewer than 16 levels, and the elements are whole again after gives in
/// orders of their own: runs of mixed lengths, given back out of order twice over, leave as many
/// runs of the longest as a new set has.
#[test]
fn runs_of_level_elements_split_and_join() {
    let filled = |runs: &mut LevelRuns, levels: &mut dyn FnMut(usize) -> u32| {
        let mut held: Vec<(u32, u32)> = Vec::new();
        loop {
            let levels = levels(held.len());
            match runs.take(levels) {
                Some(first) => held.push((first, levels)),
                None => return held,
            }
        }
    };
    let whole = |runs: &mut LevelRuns| {
        let held = filled(runs, &mut |_| 15);
        assert_eq!(held.len(), 4096);
        held.into_iter().for_each(|(first, n)| runs.give(first, n));
    };
    let mut runs = LevelRuns::new();
    for (levels, count) in [(1, 65_520), (2, 32_760), (3, 16_380), (8, 8190), (9, 4096)] {
        let held = filled(&mut runs, &mut |_| levels);
        assert_eq!(held.len(), count, "{levels} levels");
        for (first, levels) in held {
            runs.give(first, levels);
        }
        whole(&mut runs);
    }
    // A step of 7 through the counts 1 to 15, so neighbours differ.
    let mixed = &mut |at: usize| 1 + (at as u32 * 7) % 15;
    let mut held = filled(&mut runs, mixed);
    let mut taken = vec![false; 65_536];
    for &(first, levels) in &held {
        let last = first + levels - 1;
        assert!(first >= 65_536 && last < STORAGE_NULL, "{first} {levels}");
        for element in first..=last {
            let taken = &mut taken[element as usize - 65_536];
            assert!(!std::mem::replace(taken, true), "{element} twice");
        }
    }
    // Every third goes, the rest is filled up again, and all go from the middle outward.
    let mut at = 0;
    held.retain(|&(first, levels)| {
        at += 1;
        let keep = at % 3 != 0;
        if !keep {
            runs.give(first, levels);
        }
        keep
    });
    held.extend(filled(&mut runs, mixed));
    let middle = held.len() / 2;
    let (low, high) = held.split_at(middle);
    for &(first, levels) in low.iter().rev().chain(high) {
        runs.give(first, levels);
    }
    whole(&mut runs);
}

/// Every `vkUpdateDescriptorSets` call of the product's sources is one of these: set 1's fill,
/// set 2's, both as they are made, and `Arrays::update`, which ends its nulls; a set of a kernel's
/// buffers, a set of input attachments, and the own kernels' one image, whose command buffers
/// count nothing. So a write of set 1 or set 2 once made goes through `Arrays::update`.
#[test]
fn every_later_write_of_set_1_and_set_2_goes_through_one_call() {
    let calls: Vec<(String, usize)> = (crate::tests::product_sources().into_iter())
        .map(|(path, text)| (path, text.matches(".update_descriptor_sets(").count()))
        .filter(|&(_, calls)| calls > 0)
        .collect();
    let want = [
        ("arrays.rs", 3),
        ("bound.rs", 1),
        ("own.rs", 1),
        ("render_encoder.rs", 1),
    ];
    let want = want.map(|(path, calls)| (path.to_owned(), calls));
    assert_eq!(calls, want, "each source and its calls");
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use super::refusal;
    use crate::arrays::{
        layout_counts, make_plane_set, supported, with_arrays_layout, with_planes_layout, Arrays,
        Written, PLANE_NULL, SAMPLED_BINDING, SAMPLED_NULL, STORAGE_BINDING, STORAGE_NULL,
    };
    use crate::tests::devices_of_the_cfgs_kind;
    use crate::{
        Device, DeviceOptions, IndexClass, MemoryClass, PixelFormat, Refusal, SamplerDescriptor,
        StorageMode, TextureDescriptor, TextureType, TextureUsage,
    };
    use ash::vk;
    use std::ops::Range;
    use std::time::Instant;

    /// How many objects of each class are made again at an index another left, past the
    /// class's capacity.
    const AGAIN: u32 = 128;

    /// One object `make` makes at every index of `indices` of `class`, through one grant of
    /// them, then [`AGAIN`] of them each dropped and made again at the index it left, as a
    /// consumer reuses an index: the descriptor-slot gauge counts them on top of what it counted
    /// before while they live, and is back to that once they are gone.
    fn fill_past_capacity<T>(
        name: &str,
        device: &Device,
        (class, indices): (IndexClass, Range<u32>),
        make: impl Fn(u32) -> T,
    ) {
        let counters = device.counters();
        let before = counters.gauges().descriptor_slots;
        let Range { start, end } = indices;
        let _grant = (device.grant_indices(class, start, end - start))
            .unwrap_or_else(|error| panic!("{name}: {class:?}: {error}"));
        let mut live: Vec<Option<T>> = (start..end).map(|index| Some(make(index))).collect();
        let full = before + u64::from(end - start);
        assert_eq!(
            counters.gauges().descriptor_slots,
            full,
            "{name}: {class:?}"
        );
        for (object, index) in live.iter_mut().zip(start..start + AGAIN) {
            drop(object.take());
            *object = Some(make(index));
        }
        assert_eq!(
            counters.gauges().descriptor_slots,
            full,
            "{name}: {class:?}"
        );
        drop(live);
        assert_eq!(
            counters.gauges().descriptor_slots,
            before,
            "{name}: {class:?}"
        );
    }

    /// Set 1's arrays filled past their capacity: 3,999 sampler states and 128 more, through one
    /// grant; a texture of shader-write usage at the first texture index and 65,534 views of it
    /// at every other, both elements written at each, and 128 views more. Every make is
    /// unwrapped, and the descriptor-slot gauge counts each index once, so no object took an index
    /// another held.
    #[test]
    fn every_device_fills_set_1_past_its_capacity() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(
            !devices.is_empty(),
            "the loader lists no device of this cfg's kind"
        );
        for (name, physical) in devices {
            let device = Device::new(&physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let counters = device.counters();
            let sampler = SamplerDescriptor::new();
            let class = IndexClass::Sampler;
            fill_past_capacity(&name, &device, (class, class.range()), |index| {
                (device.new_sampler_state(&sampler, index))
                    .unwrap_or_else(|error| panic!("{name}: sampler {index}: {error}"))
            });
            let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 1, 1);
            d.usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
            d.storage_mode = StorageMode::Private;
            let Range { start, end } = IndexClass::Texture.range();
            let _first = (device.grant_indices(IndexClass::Texture, start, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let texture = (device.new_texture(&d, Some(start)))
                .unwrap_or_else(|error| panic!("{name}: texture {start}: {error}"));
            let rest = (IndexClass::Texture, start + 1..end);
            fill_past_capacity(&name, &device, rest, |index| {
                (texture.new_texture_view(d.pixel_format, d.texture_type, 0..1, 0..1, Some(index)))
                    .unwrap_or_else(|error| panic!("{name}: view {index}: {error}"))
            });
            drop(texture);
            drop(device);
            let gauges = counters.gauges();
            assert_eq!(
                (gauges.samplers, gauges.textures, gauges.descriptor_slots),
                (0, 0, 0),
                "{name}"
            );
        }
    }

    /// Each placement and each vacating of a texture or a texture buffer is one
    /// `vkUpdateDescriptorSets` call (`Arrays::updates`), whatever elements it writes: a plain
    /// texture at an index; a texture that displaces it there (its texel-buffer elements, its
    /// second element and set 2's written null too); a texture buffer that displaces that (the
    /// texture elements null); a colour render target, whose second element a draw reads an
    /// attachment through; the render target's vacating (its second element null); and the
    /// texture buffer's. A vacating runs on the reaper's side, so each is read once the
    /// descriptor-slot gauge fell.
    #[test]
    fn every_device_writes_a_placement_s_or_a_vacating_s_elements_in_one_call() {
        let instance = crate::tests::validation::instance(&[]);
        for (name, physical) in devices_of_the_cfgs_kind(&instance) {
            let device = Device::new(&physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let core = device.core();
            let counters = device.counters();
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let calls = || core.arrays.updates();
            let slots = || counters.gauges().descriptor_slots;
            let fell_to = |slots_then: u64| {
                let deadline = Instant::now() + std::time::Duration::from_secs(20);
                while slots() > slots_then {
                    assert!(Instant::now() < deadline, "{name}: a vacating never ran");
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            };
            let mut seen = Vec::new();
            let mut count = |shape: &'static str, before: u64| seen.push((shape, calls() - before));
            let texture = |usage: TextureUsage, index: u32| {
                let mut d =
                    TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 4, 4);
                d.usage = usage;
                d.storage_mode = StorageMode::Private;
                (device.new_texture(&d, Some(index)))
                    .unwrap_or_else(|error| panic!("{name}: a texture at {index}: {error}"))
            };
            let read_write = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
            let before = calls();
            let plain = texture(read_write, 1);
            count("plain", before);
            let before = calls();
            let displacing = texture(read_write, 1);
            count("displacing", before);
            let block = (device.take_block(MemoryClass::Shared, 4096)).expect("a block");
            let data = (device.new_buffer(block.id, 0, 4096, None)).expect("a buffer");
            let mut d =
                TextureDescriptor::new(TextureType::TextureBuffer, PixelFormat::R32Uint, 4, 1);
            d.usage = TextureUsage::SHADER_READ;
            let before = calls();
            let texels = (data.new_texture(&d, Some(1), 0, 16))
                .unwrap_or_else(|error| panic!("{name}: a texture buffer: {error}"));
            count("texels_displacing", before);
            let before = calls();
            let target = texture(TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ, 2);
            count("render_target", before);
            let (before, held) = (calls(), slots());
            drop(target);
            fell_to(held - 1);
            count("render_target_vacated", before);
            let (before, held) = (calls(), slots());
            drop(texels);
            fell_to(held - 1);
            count("texels_vacated", before);
            assert!(
                seen.iter().all(|&(_, calls)| calls == 1),
                "{name}: the vkUpdateDescriptorSets calls of each placement and vacating: {seen:?}"
            );
            println!("{name}: one call each: {seen:?}");
            drop((plain, displacing, data, block, device));
        }
    }

    /// Whether `call` (`Arrays::calls`) leaves a view the last write of an image array: set 1's
    /// sampled or storage textures, or set 2's second planes.
    fn leaves_a_view(set: vk::DescriptorSet, call: &[Written]) -> bool {
        (call.iter().enumerate()).any(|(at, &(of, binding, _, null))| {
            let image = of != set || [SAMPLED_BINDING, STORAGE_BINDING].contains(&binding);
            let last = !(call[at + 1..].iter()).any(|later| (later.0, later.1) == (of, binding));
            image && last && !null
        })
    }

    /// No call that writes set 1 or set 2 leaves a view the last write of an image array
    /// (`Arrays::calls`): a colour render target's placement and its vacating; a texture that
    /// displaces a render target; a texture shaders only write, whose storage element names a
    /// view; a texture buffer that displaces that; and, where the device holds the second-plane array, a texture
    /// of a format held in two planes. Each null that ends a call lies at its array's own null
    /// element, which no object is placed at.
    #[test]
    fn no_call_leaves_a_view_an_image_array_s_last_write() {
        let instance = crate::tests::validation::instance(&[]);
        for (name, physical) in devices_of_the_cfgs_kind(&instance) {
            let device = Device::new(&physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let core = device.core();
            let counters = device.counters();
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let slots = || counters.gauges().descriptor_slots;
            let fell_to = |slots_then: u64| {
                let deadline = Instant::now() + std::time::Duration::from_secs(20);
                while slots() > slots_then {
                    assert!(Instant::now() < deadline, "{name}: a vacating never ran");
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            };
            let texture = |format: PixelFormat, usage: TextureUsage, index: u32| {
                let mut d = TextureDescriptor::new(TextureType::Type2D, format, 4, 4);
                d.usage = usage;
                d.storage_mode = StorageMode::Private;
                (device.new_texture(&d, Some(index)))
                    .unwrap_or_else(|error| panic!("{name}: a texture at {index}: {error}"))
            };
            let color = PixelFormat::RGBA8Unorm;
            let from = core.arrays.calls().len();
            let target = texture(color, TextureUsage::RENDER_TARGET, 1);
            let vacated = texture(color, TextureUsage::RENDER_TARGET, 2);
            let held = slots();
            drop(vacated);
            fell_to(held - 1);
            let read_write = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
            let displacing = texture(color, read_write, 1);
            let written = texture(color, TextureUsage::SHADER_WRITE, 3);
            let block = (device.take_block(MemoryClass::Shared, 4096)).expect("a block");
            let data = (device.new_buffer(block.id, 0, 4096, None)).expect("a buffer");
            let mut d =
                TextureDescriptor::new(TextureType::TextureBuffer, PixelFormat::R32Uint, 4, 1);
            d.usage = TextureUsage::SHADER_READ;
            let texels = (data.new_texture(&d, Some(3), 0, 16))
                .unwrap_or_else(|error| panic!("{name}: a texture buffer at 3: {error}"));
            let two = core
                .arrays
                .planes_layout()
                .map(|_| texture(PixelFormat::RGB10A82PXR10, TextureUsage::SHADER_READ, 4));
            let calls = core.arrays.calls().split_off(from);
            assert_eq!(
                calls.len(),
                6 + usize::from(two.is_some()),
                "{name}: one call for each placement and the vacating; calls: {calls:?}"
            );
            let set = core.arrays.set();
            let ending: Vec<_> = (calls.iter())
                .filter(|call| leaves_a_view(set, call))
                .collect();
            assert!(
                ending.is_empty(),
                "{name}: calls that leave a view an image array's last write: {ending:?}; every \
                 call: {calls:?}"
            );
            let ends_at = |at: usize, end: Written| {
                assert!(
                    calls[at].contains(&end),
                    "{name}: call {at} writes {end:?}; every call: {calls:?}"
                )
            };
            // The displacing texture's sampled and storage views, the write-only one's.
            for at in [3, 4] {
                ends_at(at, (set, STORAGE_BINDING, STORAGE_NULL, true));
            }
            ends_at(3, (set, SAMPLED_BINDING, SAMPLED_NULL, true));
            if two.is_some() {
                let planes = core.arrays.plane_set().expect("set 2");
                ends_at(6, (planes, 0, PLANE_NULL, true));
            }
            println!(
                "{name}: no view last in each of {} calls: {calls:?}",
                calls.len()
            );
            drop((
                target, displacing, written, texels, two, data, block, device,
            ));
        }
    }

    /// The floor's last item, asked of the created device: every device of the cfg's kind
    /// supports both of the runtime's set layouts (`vkGetDescriptorSetLayoutSupport`), the empty
    /// set 0 and set 1 of the arrays, which `Device::new` asks before it makes them. Each device
    /// prints `TAILCARD <device> set 1 fetch tail <elements>`, 0 without the tail.
    #[test]
    fn every_device_supports_the_runtimes_set_layouts() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(
            !devices.is_empty(),
            "the loader lists no device of this cfg's kind"
        );
        for (name, physical) in devices {
            let device = Device::new(&physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let raw = &device.core().device;
            let empty = vk::DescriptorSetLayoutCreateInfo::default();
            // SAFETY: the device is live, with the floor's features.
            unsafe { supported(raw, &empty, 0) }.unwrap_or_else(|error| panic!("{name}: {error}"));
            let tail = device.core().arrays.fetch_elements;
            let counts = layout_counts(tail);
            with_arrays_layout(counts, |info| {
                // SAFETY: the device is live, with the floor's features.
                unsafe { supported(raw, info, 1) }
            })
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            println!("TAILCARD {name} set 1 fetch tail {tail}");
            if device.core().translator.profile().second_planes() {
                with_planes_layout(|info| {
                    // SAFETY: the device is live, with the floor's features.
                    unsafe { supported(raw, info, 2) }
                })
                .unwrap_or_else(|error| panic!("{name}: set 2: {error}"));
                assert!(device.core().arrays.planes_layout().is_some(), "{name}");
                println!("{name}: set layout 2 supported");
            }
        }
    }

    /// Set 1 is made with the device: its two default samplers are live while it is, grants
    /// work through it, and making a second set 1 with every element written is timed.
    #[test]
    fn set_1_is_filled_at_creation() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(
            !devices.is_empty(),
            "the loader lists no device of this cfg's kind"
        );
        for (name, physical) in devices {
            let opened = Instant::now();
            let device = Device::new(&physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let micros = opened.elapsed().as_micros();
            println!("M2V-TIMING device_new/{name} {micros} us");
            let counters = device.counters();
            assert_eq!(counters.gauges().device_samplers, 2, "{name}");
            let _grant = device
                .grant_indices(IndexClass::Texture, 4096, 64)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(
                refusal(device.grant_indices(IndexClass::Texture, 4100, 1)),
                Refusal::IndicesGranted {
                    class: IndexClass::Texture,
                    index: 4100
                },
                "{name}"
            );
            let core = device.core();
            let start = Instant::now();
            // SAFETY: the device is live and made at the floor.
            let buffers = match core.translator.profile().binds_kernel_buffers() {
                true => metal2vulkan::device::KERNEL_BUFFER_BINDINGS,
                false => 0,
            };
            let planes = core.translator.profile().second_planes();
            let inputs = match core.capabilities.feedback_loop {
                true => 0,
                false => core.capabilities.in_place_colors,
            };
            let made = (buffers, planes, inputs, core.arrays.fetch_elements);
            let second = unsafe { Arrays::new(&core.device, &counters, made) }
                .unwrap_or_else(|error| panic!("{name}: a second set 1: {error}"));
            let micros = start.elapsed().as_micros();
            assert_eq!(counters.gauges().device_samplers, 4, "{name}");
            // SAFETY: nothing used the second set 1 or a layout made from it.
            unsafe { second.destroy(&core.device, &counters) };
            assert_eq!(counters.gauges().device_samplers, 2, "{name}");
            println!("M2V-TIMING set1_make/{name} {micros} us");
            drop(device);
            assert_eq!(counters.gauges().device_samplers, 0, "{name}");
        }
    }

    /// Set 2 on each device of the cfg's kind whose limits hold the second-plane array: none with
    /// the device (`Gauges::second_plane_sets` 0, no set), one where asked, the same set when
    /// asked again (the gauge 1), and none once the device drops (the gauge 0). The device's
    /// second pipeline layout, of the pipelines that read set 2, is made exactly where set 2's
    /// layout is, and no texture with a second plane lives on a new device
    /// (`Gauges::two_plane_textures` 0).
    #[test]
    fn set_2_is_made_once_where_asked_and_gone_with_the_device() {
        let instance = crate::tests::validation::instance(&[]);
        for (name, physical) in devices_of_the_cfgs_kind(&instance) {
            let device = Device::new(&physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let core = device.core();
            assert_eq!(
                core.planes_layout.is_some(),
                core.arrays.planes_layout().is_some(),
                "{name}"
            );
            if !core.translator.profile().second_planes() {
                println!("{name}: no second-plane array");
                continue;
            }
            assert!(core.planes_layout.is_some(), "{name}");
            let counters = device.counters();
            assert_eq!(counters.gauges().two_plane_textures, 0, "{name}");
            assert_eq!(counters.gauges().second_plane_sets, 0, "{name}");
            assert_eq!(core.arrays.plane_set(), None, "{name}");
            // SAFETY: the device is live and the set is its own.
            let made = unsafe { core.arrays.plane_set_made(&core.device, &counters) };
            let first = made.unwrap_or_else(|error| panic!("{name}: {error}"));
            assert!(first.is_some(), "{name}");
            // SAFETY: as above.
            let again = unsafe { core.arrays.plane_set_made(&core.device, &counters) };
            assert_eq!(again.ok().flatten(), first, "{name}");
            assert_eq!(core.arrays.plane_set(), first, "{name}");
            assert_eq!(counters.gauges().second_plane_sets, 1, "{name}");
            drop(device);
            assert_eq!(counters.gauges().second_plane_sets, 0, "{name}");
        }
    }

    /// The device's memory in use, each heap's `heapUsage` (`VK_EXT_memory_budget`) summed, and the
    /// process's resident bytes: `None` for either the device or the host does not answer.
    fn memory_in_use(
        instance: &crate::Instance,
        physical: vk::PhysicalDevice,
    ) -> (Option<u64>, Option<u64>) {
        let (_, vk_instance) = instance.raw();
        // SAFETY: `physical` is one of `instance`'s.
        let extensions = unsafe { vk_instance.enumerate_device_extension_properties(physical) }
            .unwrap_or_default();
        let budget = extensions
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(ash::ext::memory_budget::NAME));
        let device = budget.then(|| {
            let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            let mut properties =
                vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
            // SAFETY: `physical` is one of `instance`'s, and it supports `VK_EXT_memory_budget`.
            unsafe {
                vk_instance.get_physical_device_memory_properties2(physical, &mut properties)
            };
            let heaps = properties.memory_properties.memory_heap_count as usize;
            budget.heap_usage[..heaps].iter().sum()
        });
        let statm = std::fs::read_to_string("/proc/self/statm").ok();
        let resident = statm
            .as_deref()
            .and_then(|s| s.split_whitespace().nth(1))
            .and_then(|pages| pages.parse::<u64>().ok())
            .map(|pages| pages * 4096);
        (device, resident)
    }

    /// Set 2's memory on each device of the cfg's kind that holds the second-plane array
    /// (`DeviceProfile::second_planes`): its pool and set made, every element written null
    /// (`make_plane_set`), three times, with the device's memory in use (`VK_EXT_memory_budget`)
    /// and the process's resident bytes read before and after each. Prints one `M2V-BYTES
    /// second_plane_bytes` line per device, the medians of the growth.
    #[test]
    fn the_second_plane_arrays_memory_is_measured() {
        let instance = crate::tests::validation::instance(&[]);
        for (name, physical) in devices_of_the_cfgs_kind(&instance) {
            let device = Device::new(&physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let core = device.core();
            let Some(layout) = core.arrays.planes_layout() else {
                println!("M2V-BYTES second_plane_bytes/{name} no array");
                continue;
            };
            let mut grown = [(0i64, 0i64); 3];
            for run in grown.iter_mut() {
                let before = memory_in_use(&instance, physical.raw());
                // SAFETY: the device is live, with `nullDescriptor`, and the layout is its set 2's.
                let (pool, _) = unsafe { make_plane_set(&core.device, layout) }
                    .unwrap_or_else(|error| panic!("{name}: set 2: {error}"));
                let after = memory_in_use(&instance, physical.raw());
                // SAFETY: nothing used the set; destroying the pool frees it.
                unsafe { core.device.destroy_descriptor_pool(pool, None) };
                let delta = |a: Option<u64>, b: Option<u64>| match (a, b) {
                    (Some(a), Some(b)) => b as i64 - a as i64,
                    _ => -1,
                };
                *run = (delta(before.0, after.0), delta(before.1, after.1));
            }
            let median = |pick: fn((i64, i64)) -> i64| {
                let mut v = grown.map(pick);
                v.sort_unstable();
                v[1]
            };
            println!(
                "M2V-BYTES second_plane_bytes/{name} device {} host {} (set 2's pool and set, \
                 the medians of three; -1 where not answered)",
                median(|g| g.0),
                median(|g| g.1),
            );
        }
    }
}
