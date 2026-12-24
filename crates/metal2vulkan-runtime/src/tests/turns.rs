//! Where the driver-bug row `floor::DriverBug::WrongPages` applies, each submit info the
//! runtime gives the driver waits for the one before it, and on every other driver none waits: the
//! one place that calls `vkQueueSubmit2`, and, under a device cfg, the infos of the guest's and of
//! the runtime's own submissions on every device of the cfg's kind, with the row set by a stand-in
//! for the driver's. What the order does to the wrong pages, the soak of `tests::page_places` shows
//! on a driver of the row.

use crate::tests::product_sources;

/// Work goes to the queue in two places: `vkQueueSubmit2` in `submit::queue_submit2`, the one
/// that knows the row, and the sparse binds of a dma-buf's import, which no
/// Windows device takes.
#[test]
fn every_submission_goes_through_one_place() {
    let calls = [
        ".queue_submit(",
        ".queue_submit2(",
        ".queue_bind_sparse(",
        ".queue_present(",
    ];
    let mut places: Vec<(String, &str)> = Vec::new();
    for (file, text) in product_sources() {
        for line in text.lines() {
            let code = line.split("//").next().unwrap_or("");
            let named = calls.into_iter().filter(|call| code.contains(call));
            places.extend(named.map(|call| (file.clone(), call)));
        }
    }
    places.sort();
    assert_eq!(
        places,
        [
            ("import.rs".to_owned(), ".queue_bind_sparse("),
            ("submit.rs".to_owned(), ".queue_submit2("),
        ]
    );
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::device::lock;
    use crate::floor::DriverBug;
    use crate::submit::GoneInfo;
    use crate::tests::command::on_device::{each_device, finished};
    use crate::{Device, MemoryClass};
    use ash::vk::PipelineStageFlags2;

    const BYTES: u64 = 4096;

    /// The infos the driver took of six command buffers of two queues, committed one after the
    /// other and none waited for before the next, and of one submission of the runtime's own.
    fn gone(name: &str, device: &Device) -> Vec<GoneInfo> {
        let block = (device.take_block(MemoryClass::Shared, BYTES))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let buffer = (device.new_buffer(block.id, 0, BYTES, None))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let core = device.core();
        *lock(&core.work.gone_infos) = Some(Vec::new());
        let queues = [(); 2].map(|()| device.new_command_queue(8).expect("a queue"));
        let mut committed = Vec::new();
        for value in 0..3 {
            for queue in &queues {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
                (blit.fill_buffer(&buffer, 0..BYTES, value)).expect("a fill");
                blit.end_encoding();
                command_buffer.commit().expect("a commit");
                committed.push(command_buffer);
            }
        }
        for command_buffer in &committed {
            finished(name, command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
        }
        // The queue is free: every command buffer has completed.
        assert!(core.settle.ask(core).is_none(), "{name}: a lost device");
        core.wait_idle();
        (lock(&core.work.gone_infos).take()).expect("the infos kept")
    }

    /// Each info after the first waits, at every command, for a value the info before it signals
    /// at every command, and the first for one of the same semaphore.
    #[test]
    fn every_device_runs_one_submission_at_a_time_under_the_driver_bug_row() {
        each_device(|name, _, device| {
            let own = device.core().has_bug(DriverBug::WrongPages);
            println!("turns: {name}: its driver's row {own}");
            let check = |row: bool| {
                let infos = gone(name, &device);
                let count = infos.len();
                assert!(count >= 2, "{name}: {count} infos");
                if !row {
                    let waiting = infos.iter().filter(|info| !info.waits.is_empty());
                    assert_eq!(waiting.count(), 0, "{name}: infos that wait, of {count}");
                    return;
                }
                for (at, info) in infos.iter().enumerate() {
                    let [(semaphore, value, stages)] = info.waits[..] else {
                        panic!(
                            "{name}: info {at} of {count} has {} waits",
                            info.waits.len()
                        );
                    };
                    assert!(stages == PipelineStageFlags2::ALL_COMMANDS, "{name}: {at}");
                    let next = (semaphore, value + 1, stages);
                    assert!(info.signals.contains(&next), "{name}: info {at} of {count}");
                    if let Some(before) = at.checked_sub(1) {
                        let met = infos[before].signals.contains(&(semaphore, value, stages));
                        assert!(met, "{name}: info {at} of {count} waits for another");
                    }
                }
            };
            check(own);
            lock(&device.core().stands.driver_bugs).push(DriverBug::WrongPages);
            check(true);
        });
    }
}
