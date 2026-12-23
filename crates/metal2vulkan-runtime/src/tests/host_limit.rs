//! The consumer's host-memory limit (`DeviceOptions::host_memory_limit`), under a device cfg on
//! every device of the cfg's kind: the bytes the runtime holds in host memory that count against
//! it (`Gauges::host_bytes`), the pool's Shared allocations and its Private memory where the
//! device's memory is the host's (`Device::has_unified_memory`) or where it spilled out of the
//! Private type, their sum once no allocation is being made, stay within it. Each take
//! below is longer than a unit, so it makes an allocation of its own on the test's thread, unless
//! it says otherwise; (a) to (d) hold the block-maker thread's makes ahead of need
//! (`Pool::hold_ahead`), so the charge moves with the test's takes and frees alone, and every test
//! holds the idle clock (`Pool::hold_idle_clock`), so nothing idle is freed by its age. The charge
//! the device holds once it settled is `held`.
//!
//! - (a) A Shared take one granule past the limit is `Limit::HostMemory` with the limit, `held`
//!   and its length, before the driver is called: the gauges a make moves are as they were. A
//!   take to the limit is made, and the charge is the limit; once it is freed, `held` again.
//! - (b) On the tests' full device (`Stands::fail_private`), a Private take that spills one granule
//!   past the limit is `Limit::HostMemory`; one that spills to the limit is made, not
//!   device-local. A device whose buffers take no other memory type (lavapipe's one) spills
//!   nothing, and the test says so. With unified memory the refusal comes before the Private type
//!   is asked.
//! - (c) With no limit, a Shared take one granule past where (a)'s limit stands is made, its bytes
//!   counted.
//! - (d) Shared takes until the limit refuses one: a Private take in its own type before them takes
//!   its bytes of the charge with unified memory and none without, the charge never passes the limit, the refusal comes at the take the
//!   limit no longer holds, and once every block is freed the charge is `held` again.
//! - (e) The block-maker thread's make ahead of need that the limit refuses is not made, nothing
//!   marks its class failed, and the thread finishes its pass: it does not try again while the
//!   charge stands. Once the block that held the charge is given back and freed, the thread makes
//!   it. Where the device spills (the tests' full device), that block is a spilled Private one, so
//!   the Shared class sees no take or give-back between its refused make and the one that goes.
//! - (f) In both forms of a device (its own, and the view of a device without unified memory): a
//!   Private take one granule past the limit is refused as (a)'s where the memory is the host's,
//!   and made uncharged where it is not.
//! - (g) In both forms, with 12 MiB left under the limit and no unit of the pool free: a texture of
//!   8 MiB is made where the memory is the host's, in memory of its own as a texture block would
//!   pass the limit, and charged; a second is `Limit::HostMemory`; the first's drop gives its
//!   charge back. Where the memory is not the host's both are made uncharged.

use crate::memory::GRANULE;
use crate::tests::command::on_device::{
    each_device, each_device_in_both_forms_with, each_device_with, stocked, within, Stocked,
    PATIENCE,
};
use crate::tests::labels::Label;
use crate::{
    Block, Device, DeviceOptions, Error, Gauges, Limit, MemoryClass, PixelFormat,
    TextureDescriptor, TextureType, TextureUsage,
};
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

/// The limit the tests open their devices with: room for takes of several units past what a
/// settled device holds.
const LIMIT: u64 = 256 << 20;

/// The options of a device under [`LIMIT`].
fn limited() -> DeviceOptions {
    DeviceOptions {
        host_memory_limit: Some(LIMIT),
        ..DeviceOptions::default()
    }
}

/// Holds the pool with a wholly free unit of each class ([`stocked`]), then has the block-maker
/// thread free every idle allocation but the reserves, so a refused call's own free of idle memory
/// finds none of the charge to give back.
fn settle<'a>(name: &str, device: &'a Device) -> Stocked<'a> {
    let core = device.core();
    let stocked = stocked(core);
    assert!(
        core.pool.free_idle_now(Instant::now() + PATIENCE),
        "{name}: the block-maker thread's answer"
    );
    stocked
}

/// The charge, checked against the gauges it is the sum of.
fn charge(name: &str, device: &Device) -> u64 {
    let gauges = device.counters().gauges();
    let private = match device.has_unified_memory() {
        true => gauges.private_allocation_bytes + gauges.texture_own_bytes,
        false => gauges.spilled_bytes,
    };
    assert_eq!(
        gauges.host_bytes,
        gauges.shared_allocation_bytes + private,
        "{name}: the charge is the Shared allocations' bytes and the Private ones the host holds: \
         {gauges:?}"
    );
    gauges.host_bytes
}

/// The bytes left under the limit at a charge of `held`: a multiple of the granule, of at least
/// two units.
fn room(name: &str, held: u64) -> u64 {
    let unit = MemoryClass::Shared.block_len();
    assert!(
        held + 2 * unit <= LIMIT,
        "{name}: the settled device's charge, {held} bytes, leaves less than two units under the \
         limit"
    );
    assert!(
        (LIMIT - held).is_multiple_of(GRANULE),
        "{name}: the settled device's charge, {held} bytes, is not a multiple of the granule"
    );
    LIMIT - held
}

/// The gauges a make of the pool moves, which a refused one leaves as they were. (The device's
/// count of allocations, which a refused call's free of idle memory may lower, is checked apart.)
fn made(gauges: &Gauges) -> [u64; 5] {
    [
        gauges.host_bytes,
        gauges.shared_allocation_bytes,
        gauges.private_allocation_bytes,
        gauges.spilled_bytes,
        gauges.allocations_in_use,
    ]
}

/// Asserts that a refused or failed take moved none of the gauges a make of the pool moves from
/// `before`, and made no allocation.
fn moved_nothing(name: &str, device: &Device, before: &Gauges) {
    let now = device.counters().gauges();
    assert_eq!(made(&now), made(before), "{name}: the take moved nothing");
    assert!(
        now.blocks <= before.blocks,
        "{name}: the take made an allocation"
    );
}

/// Asserts that `taken`, `what`, is the limit's refusal of `len` bytes at a charge of `held`.
fn refused(
    name: &str,
    device: &Device,
    what: &str,
    taken: Result<Block, Error>,
    held: u64,
    len: u64,
) {
    match taken {
        Err(Error::Limit(Limit::HostMemory {
            limit,
            held: at,
            len: asked,
        })) => assert_eq!(
            (limit, at, asked),
            (LIMIT, held, len),
            "{name}: {what}: the refusal's limit, charge and length"
        ),
        Err(error) => panic!("{name}: {what}: {error}"),
        Ok(block) => panic!(
            "{name}: {what} went: a block of {} bytes, the charge at {} past the limit of {LIMIT}",
            block.len,
            device.counters().gauges().host_bytes
        ),
    }
}

/// Takes a block of `class` and `len` bytes.
fn take(name: &str, device: &Device, class: MemoryClass, len: u64) -> Block {
    (device.take_block(class, len))
        .unwrap_or_else(|error| panic!("{name}: a {class:?} take of {len} bytes: {error}"))
}

/// Gives `blocks` back, then has the block-maker thread free what is idle (the reserves kept)
/// until the charge is `held` again.
fn free_back(name: &str, device: &Device, blocks: Vec<Block>, held: u64) {
    for block in blocks {
        (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: a release: {error}"));
    }
    let pool = &device.core().pool;
    within("the charge back where it was", || {
        assert!(
            pool.free_idle_now(Instant::now() + PATIENCE),
            "{name}: the block-maker thread's answer"
        );
        charge(name, device) == held
    });
}

/// (a) A Shared take one granule past the limit is refused with what it met, and moves nothing; a
/// take to the limit is made; its free gives the charge back.
#[test]
fn a_shared_take_past_the_host_limit_is_refused_and_one_to_it_is_made() {
    each_device_with(Label::HostLimitShared, limited, |name, _, device| {
        let _stocked = settle(name, &device);
        let held = charge(name, &device);
        let room = room(name, held);
        let before = device.counters().gauges();
        let past = device.take_block(MemoryClass::Shared, room + GRANULE);
        let what = "a Shared take one granule past the limit";
        refused(name, &device, what, past, held, room + GRANULE);
        moved_nothing(name, &device, &before);
        let at = take(name, &device, MemoryClass::Shared, room);
        assert_eq!(
            charge(name, &device),
            LIMIT,
            "{name}: the charge at the limit"
        );
        println!(
            "host limit: {name}: a Shared take of {} bytes refused at a charge of {held}, one of \
             {room} made",
            room + GRANULE
        );
        free_back(name, &device, vec![at], held);
    });
}

/// (b) On the tests' full device, a Private take that spills one granule past the limit is
/// refused; one that spills to the limit is made.
#[test]
fn a_spill_past_the_host_limit_is_refused_and_one_to_it_is_made() {
    each_device_with(Label::HostLimitSpill, limited, |name, _, device| {
        let core = device.core();
        let _stocked = settle(name, &device);
        let held = charge(name, &device);
        let room = room(name, held);
        let before = device.counters().gauges();
        // Every call of the Private type fails out of device memory from here.
        core.stands.fail_private.store(u32::MAX, Relaxed);
        let past = device.take_block(MemoryClass::Private, room + GRANULE);
        let spills = !matches!(&past, Err(error) if error.is_out_of_device_memory());
        if spills {
            let what = "a Private take that spills one granule past the limit";
            refused(name, &device, what, past, held, room + GRANULE);
        }
        moved_nothing(name, &device, &before);
        let at = device.take_block(MemoryClass::Private, room);
        core.stands.fail_private.store(0, Relaxed);
        let at = match at {
            Ok(at) => at,
            Err(error) if error.is_out_of_device_memory() => {
                moved_nothing(name, &device, &before);
                println!("host limit: {name}: a Private block spills: false");
                return;
            }
            Err(error) => panic!("{name}: a spill to the limit: {error}"),
        };
        assert!(
            spills,
            "{name}: one length spills and a longer one does not"
        );
        assert!(!at.device_local, "{name}: the block at the limit spilled");
        assert_eq!(
            charge(name, &device),
            LIMIT,
            "{name}: the charge at the limit"
        );
        println!(
            "host limit: {name}: a Private block spills: true; a spill of {} bytes refused at a \
             charge of {held}, one of {room} made",
            room + GRANULE
        );
        free_back(name, &device, vec![at], held);
    });
}

/// (c) With no limit, a take one granule past where (a)'s limit stands is made, and counted.
#[test]
fn with_no_host_limit_a_take_past_where_it_would_stand_is_made() {
    each_device(Label::HostLimitNone, |name, _, device| {
        let _stocked = settle(name, &device);
        let held = charge(name, &device);
        let len = room(name, held) + GRANULE;
        let block = take(name, &device, MemoryClass::Shared, len);
        assert_eq!(
            charge(name, &device),
            held + len,
            "{name}: the take counted"
        );
        println!("host limit: {name}: no limit: a Shared take of {len} bytes made at {held}");
        free_back(name, &device, vec![block], held);
    });
}

/// (d) Shared takes until the limit refuses one: the charge stays within the limit, a Private take
/// in its own type takes its bytes of it with unified memory and none without, and every free gives
/// it back.
#[test]
fn the_host_charge_stays_within_the_limit_and_comes_back_once_freed() {
    each_device_with(Label::HostLimitFill, limited, |name, _, device| {
        let _stocked = settle(name, &device);
        let held = charge(name, &device);
        let len = 2 * MemoryClass::Shared.block_len();
        let private = take(name, &device, MemoryClass::Private, len);
        let start = charge(name, &device);
        if private.device_local {
            assert_eq!(
                start,
                held + len * u64::from(device.has_unified_memory()),
                "{name}: the charge of a Private block in its own type"
            );
        }
        let holds = (LIMIT - start) / len;
        let mut blocks = vec![private];
        let mut shared = 0;
        let refusal = loop {
            match device.take_block(MemoryClass::Shared, len) {
                Ok(block) => {
                    blocks.push(block);
                    shared += 1;
                    let now = charge(name, &device);
                    assert!(
                        now <= LIMIT,
                        "{name}: {shared} Shared takes of {len} bytes from a charge of {start} \
                         took it to {now}, past the limit of {LIMIT}"
                    );
                }
                Err(error) => break error,
            }
        };
        let at = charge(name, &device);
        match refusal {
            Error::Limit(Limit::HostMemory {
                limit,
                held,
                len: asked,
            }) => assert_eq!(
                (limit, held, asked),
                (LIMIT, at, len),
                "{name}: the refusal's limit, charge and length"
            ),
            error => panic!("{name}: Shared take {}: {error}", shared + 1),
        }
        assert!(
            at + len > LIMIT && shared >= holds,
            "{name}: refused at a charge of {at} after {shared} takes, where {holds} fit"
        );
        println!("host limit: {name}: {shared} Shared takes of {len} bytes made, the next refused");
        free_back(name, &device, blocks, held);
    });
}

/// (e) The block-maker thread's make ahead of need that the limit refuses: not made, its class
/// not marked failed, no make tried again while the charge stands; made once the charge falls.
#[test]
fn a_make_ahead_of_need_the_host_limit_refuses_is_made_once_the_charge_falls() {
    each_device_with(Label::HostLimitAhead, limited, |name, _, device| {
        let core = device.core();
        let _clock = settle(name, &device).clock;
        let unit = MemoryClass::Shared.block_len();
        let held = charge(name, &device);
        // A block that leaves half a unit under the limit: a spilled Private one on the tests'
        // full device where the device spills, else a Shared one.
        let long = room(name, held) - unit / 2;
        core.stands.fail_private.store(u32::MAX, Relaxed);
        let spilled = device.take_block(MemoryClass::Private, long);
        core.stands.fail_private.store(0, Relaxed);
        let (block, spills) = match spilled {
            Ok(block) => {
                assert!(!block.device_local, "{name}: the Private block spilled");
                (block, true)
            }
            Err(error) if error.is_out_of_device_memory() => {
                (take(name, &device, MemoryClass::Shared, long), false)
            }
            Err(error) => panic!("{name}: a spilled Private take of {long} bytes: {error}"),
        };
        assert_eq!(
            charge(name, &device),
            held + long,
            "{name}: the block's charge"
        );
        // Takes of up to a unit, which land in the Shared class's free units, until it holds no
        // wholly free one: the block-maker thread's make ahead of need would pass the limit.
        let mut units = Vec::new();
        while core.pool.stocked(MemoryClass::Shared) {
            assert!(units.len() < 8, "{name}: eight unit takes left a unit free");
            units.push(take(name, &device, MemoryClass::Shared, unit));
            let now = charge(name, &device);
            assert!(
                now <= LIMIT,
                "{name}: the make ahead of need passed the limit: the charge at {now}"
            );
        }
        // A pass that found nothing more to do: the refused make is not tried again.
        core.pool.await_pass();
        let now = charge(name, &device);
        assert!(
            now <= LIMIT,
            "{name}: the make ahead of need passed the limit: the charge at {now}"
        );
        assert!(
            !core.pool.stocked(MemoryClass::Shared),
            "{name}: a Shared unit made past the limit"
        );
        assert!(
            !core.pool.failed(MemoryClass::Shared),
            "{name}: the refused make marked the Shared class failed"
        );
        (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: a release: {error}"));
        within("the make ahead of need made once the charge fell", || {
            core.pool.stocked(MemoryClass::Shared)
        });
        assert_eq!(
            charge(name, &device),
            held + unit,
            "{name}: the charge with the unit made"
        );
        println!(
            "host limit: {name}: a make ahead of need refused at a charge of {}, made once it \
             fell; the charge fell through a spilled Private block: {spills}",
            held + long
        );
        free_back(name, &device, units, held);
    });
}

/// (f) A Private take one granule past the limit is refused before the driver is called where the
/// device's memory is the host's, and made uncharged where it is not.
#[test]
fn a_private_take_past_the_host_limit_is_refused_where_the_memory_is_the_host_s() {
    let test = Label::HostLimitPrivate;
    each_device_in_both_forms_with(test, limited, |name, _, device| {
        let _stocked = settle(name, &device);
        let held = charge(name, &device);
        let room = room(name, held);
        let before = device.counters().gauges();
        let past = device.take_block(MemoryClass::Private, room + GRANULE);
        if device.has_unified_memory() {
            let what = "a Private take one granule past the limit";
            refused(name, &device, what, past, held, room + GRANULE);
            moved_nothing(name, &device, &before);
            let at = take(name, &device, MemoryClass::Private, room);
            assert_eq!(charge(name, &device), LIMIT, "{name}: the charge");
            println!("host limit: {name}: a Private take past the limit refused, one to it made");
            free_back(name, &device, vec![at], held);
        } else {
            let past = past.unwrap_or_else(|error| panic!("{name}: a Private take: {error}"));
            if past.device_local {
                assert_eq!(charge(name, &device), held, "{name}: no charge");
            }
            println!("host limit: {name}: a Private take past the limit made, uncharged");
            free_back(name, &device, vec![past], held);
        }
    });
}

/// (g) A texture's memory is charged as a block's: with less than a texture block left under the
/// limit a texture that fits takes memory of its own, the next is refused, and the charge comes
/// back.
#[test]
fn a_texture_past_the_host_limit_is_refused_where_the_memory_is_the_host_s() {
    const TEXTURE: u64 = 8 << 20;
    let test = Label::HostLimitTextures;
    each_device_in_both_forms_with(test, limited, |name, _, device| {
        let _stocked = settle(name, &device);
        let held = charge(name, &device);
        let unified = device.has_unified_memory();
        // The stocked unit, then all the limit has left but 12 MiB.
        let unit = MemoryClass::Private.block_len();
        let left = TEXTURE + TEXTURE / 2;
        assert!(left < unit, "{name}: a texture block would pass the limit");
        let mut blocks = vec![take(name, &device, MemoryClass::Private, unit)];
        assert!(
            !device.core().pool.stocked(MemoryClass::Private),
            "{name}: a Private unit left free"
        );
        let long = room(name, charge(name, &device)) - left;
        blocks.push(take(name, &device, MemoryClass::Private, long));
        let before = device.counters().gauges();
        let mut d =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 2048, 1024);
        d.usage = TextureUsage::RENDER_TARGET;
        let first = (device.new_texture_for_views(&d))
            .unwrap_or_else(|error| panic!("{name}: a texture within the limit: {error}"));
        let after = device.counters().gauges();
        let second = device.new_texture_for_views(&d);
        if unified {
            assert_eq!(
                before.host_bytes,
                LIMIT - left,
                "{name}: the charge left 12 MiB"
            );
            let own = after.texture_own_bytes - before.texture_own_bytes;
            assert!(own >= TEXTURE, "{name}: {own} bytes of the texture's own");
            assert_eq!(charge(name, &device), before.host_bytes + own, "{name}");
            match second {
                Err(Error::Limit(Limit::HostMemory { limit, held, len })) => assert_eq!(
                    (limit, held, len),
                    (LIMIT, before.host_bytes + own, own),
                    "{name}: the refusal's limit, charge and length"
                ),
                Err(error) => panic!("{name}: the second texture: {error}"),
                Ok(_) => panic!("{name}: the second texture went past the limit"),
            }
        } else {
            let second = second.unwrap_or_else(|error| panic!("{name}: a texture: {error}"));
            let gauges = device.counters().gauges();
            assert_eq!(
                gauges.host_bytes - before.host_bytes,
                gauges.spilled_bytes - before.spilled_bytes,
                "{name}: the textures' charge"
            );
            drop(second);
        }
        println!("host limit: {name}: a texture past the limit refused: {unified}");
        drop(first);
        // The charge is the last of the gauges a texture's free lowers.
        within("the textures' memory freed", || {
            device.counters().gauges().host_bytes == before.host_bytes
        });
        free_back(name, &device, blocks, held);
    });
}
