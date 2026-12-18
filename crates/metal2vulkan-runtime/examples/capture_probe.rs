//! Opens every physical device and reports the capture-replay probe's answer.
//!
//! The probe runs inside `Device::new` unless `METAL2VULKAN_CAPTURE_REPLAY=1`
//! forces capture-replay on (or `=0` turns it off at the floor). Run with no
//! variable set to see the probe's own verdict on this machine.

use metal2vulkan_runtime::{Device, DeviceOptions, Instance};

fn main() {
    let instance = Instance::new(&[]).expect("the Vulkan loader");
    let physicals = instance.physical_devices().expect("the physical devices");
    for (index, physical) in physicals.iter().enumerate() {
        match Device::new(physical, DeviceOptions::default()) {
            Ok(device) => println!(
                "device {index}: capture replay = {}",
                device.buffer_device_address_capture_replay()
            ),
            Err(error) => println!("device {index}: refused: {error}"),
        }
    }
}
