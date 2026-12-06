//! What a consumer that ends its process under a guest (a VM's suspend) uses before the end and
//! after the next start, under a device cfg, on every device of the cfg's kind: the wait before
//! it reads the device's memory out ([`Device::wait_idle`]), false at its timeout while a command
//! buffer is held, true once it retired, `Error::Quiesced` after a quiesce; and an event's value
//! kept across it ([`Event::restore_signaled_value`](crate::Event::restore_signaled_value)): read
//! back as set, a wait for it met at once, and the next GPU signal above it valid usage, its value
//! reached.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::devices_of_the_cfgs_kind;
    use crate::{Device, DeviceOptions, Error};
    use std::time::{Duration, Instant};

    /// How long a wait that should end at once may take.
    const PATIENCE: Duration = Duration::from_secs(30);

    /// `Device::wait_idle` waits on the runtime's own completion: on an idle device it answers
    /// true at once; with a command buffer held on a shared event's value, false at its timeout,
    /// the command buffer still in flight; once the host sets the value, true with nothing in
    /// flight; after a quiesce, `Error::Quiesced`.
    #[test]
    fn every_device_waits_idle_until_its_held_command_buffer_retires() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = Device::new(physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let core = device.core();
            let queue = device.new_command_queue(2).expect("a queue");
            let idle = |timeout: Duration| {
                (device.wait_idle(timeout)).unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            assert!(idle(PATIENCE), "{name}: a device with nothing committed");
            let release = device.new_shared_event().expect("an event");
            let held = queue.command_buffer().expect("a command buffer");
            (held.encode_wait_for_event(release.as_event(), 1)).expect("a wait");
            held.commit().expect("a commit");
            let started = Instant::now();
            assert!(
                !idle(Duration::from_millis(200)),
                "{name}: idle with a command buffer held on an event's value"
            );
            let waited = started.elapsed();
            assert!(
                waited >= Duration::from_millis(200) && core.pool.in_flight() == 1,
                "{name}: the wait answered after {waited:?}, {} in flight",
                core.pool.in_flight()
            );
            release.set_signaled_value(1);
            assert!(idle(PATIENCE), "{name}: the held command buffer released");
            assert_eq!(core.pool.in_flight(), 0, "{name}: in flight once idle");
            drop((held, queue, release));
            assert!(device.quiesce(PATIENCE), "{name}: a quiesce");
            match device.wait_idle(PATIENCE) {
                Err(Error::Quiesced) => {}
                other => panic!("{name}: a wait after a quiesce answered {other:?}"),
            }
            println!(
                "suspend: {name}: wait_idle false after {waited:?} while held, true once \
                 released, Quiesced after a quiesce"
            );
        }
    }

    /// An event's value restored on a new event is its value at once, a lower one changes
    /// nothing, a command buffer that waits for it goes at once, and one that then signals past
    /// it reaches its value: the semaphore, which counts GPU signals, is never signalled from the
    /// host, so the GPU's signal is its next count (the validation layer's log is empty, which a
    /// host signal to the Metal value breaks: `VUID-VkSubmitInfo2-semaphore-03882`).
    #[test]
    fn every_device_restores_an_event_s_value_below_its_next_gpu_signal() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let device = Device::new(physical, DeviceOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(2).expect("a queue");
            let event = device.new_event().expect("an event");
            event.restore_signaled_value(10);
            assert_eq!(event.signaled_value(), 10, "{name}: the restored value");
            event.restore_signaled_value(4);
            assert_eq!(event.signaled_value(), 10, "{name}: a lower value restored");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            (command_buffer.encode_wait_for_event(&event, 10)).expect("a wait");
            (command_buffer.encode_signal_event(&event, 11)).expect("a signal");
            command_buffer.commit().expect("a commit");
            (command_buffer.wait_until_completed()).expect("its completion");
            assert_eq!(
                event.signaled_value(),
                11,
                "{name}: the GPU's signal past it"
            );
            println!(
                "suspend: {name}: an event restored at 10 read 10, then 11 after a GPU \
                 signal"
            );
        }
    }
}
