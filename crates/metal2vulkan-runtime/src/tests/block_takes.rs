//! The user-space instructions the taking of a block of the pool, and its giving back, retire on the
//! calling thread, beside few blocks the consumer holds and beside many: a consumer takes one for
//! each allocation of its program, thousands at a time.
//!
//! Under a device cfg, on every device of the cfg's kind, in an optimised build where the kernel
//! offers the counter (`crate::tests::budget`), on a device opened without the validation layer.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::{Block, MemoryClass};

    /// The blocks of a round, and a block's bytes.
    const BLOCKS: u64 = 64;
    const BYTES: u64 = 1 << 16;
    /// The rounds run, the first few uncounted.
    const ROUNDS: usize = 24;
    /// The blocks held beside them.
    const HELD: [usize; 2] = [16, 4096];
    /// What a block's take and give-back may cost beside each of them: what the budget gate counted,
    /// 3,630 and 4,718, and 50. The list of addresses ([`crate::addresses`]) adds its share of a
    /// sorting, which hardly grows; a list kept in order by every take costs 22,000 beside the many.
    /// Open is the pool's own growth, a quarter more beside the many: their 16 allocations are full,
    /// and a take walks past them to the first with room.
    const MOST: [u64; 2] = [3_680, 4_768];

    /// A block costs at most [`MOST`] beside [`HELD`]'s few and beside its many: each count the mean
    /// of all rounds but the first, as the work put off to one block in many is every block's.
    #[test]
    fn every_device_takes_a_block_beside_many_with_no_walk_of_the_address_list() {
        let instance = crate::tests::validation::unlayered();
        crate::tests::command::on_device::on_each_device(&instance, |name, _, device| {
            let Some(mut counter) = crate::tests::budget::counter(name) else {
                return;
            };
            let take = || {
                (device.take_block(MemoryClass::Private, BYTES))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let mut held: Vec<Block> = Vec::new();
            let costs = HELD.map(|count| {
                held.extend((held.len()..count).map(|_| take()));
                let mut blocks: Vec<Block> = Vec::with_capacity(BLOCKS as usize);
                let (mut taken, mut given) = (0, 0);
                for round in 0..ROUNDS {
                    let takes = counter.measure(|| blocks.extend((0..BLOCKS).map(|_| take())));
                    let gives = counter.measure(|| blocks.clear());
                    if round >= 4 {
                        taken += takes.expect("a count").1;
                        given += gives.expect("a count").1;
                    }
                }
                let rounds = (ROUNDS as u64 - 4) * BLOCKS;
                let cost = [taken / rounds, given / rounds];
                println!(
                    "{name}: user-space instructions a block, beside {count}: {} to take, {} to \
                     give back",
                    cost[0], cost[1]
                );
                cost
            });
            crate::tests::budget::measured(name);
            for ((count, [taken, given]), most) in HELD.into_iter().zip(costs).zip(MOST) {
                let cost = taken + given;
                assert!(
                    cost <= most,
                    "{name}: {cost} instructions a block beside {count}, more than {most}"
                );
            }
        });
    }
}
