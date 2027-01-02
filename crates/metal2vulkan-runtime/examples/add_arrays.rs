//! Adds two arrays on the GPU: a whole compute program on the runtime, in the order a Metal
//! program does it. The crate's README quotes it.
//!
//! ```sh
//! cargo run -p metal2vulkan-runtime --example add_arrays
//! ```
//!
//! It takes the first Vulkan device that meets the runtime's floor, and reads its kernel from the
//! repository. `tests/readme_example.rs` runs it on a device and holds the README's code to it.

use std::error::Error;
use std::path::Path;

use metal2vulkan_runtime::{
    Buffer, CommandBufferStatus, ComputePipelineDescriptor, Device, DeviceOptions, DispatchType,
    FunctionDescriptor, Instance, Library, MemoryClass, StageSource,
};

/// The elements of each array.
const COUNT: usize = 1024;

/// The first physical device of `instance` that the runtime opens.
fn first_device(instance: &Instance) -> Result<Device, Box<dyn Error>> {
    let mut refused = String::new();
    for physical in instance.physical_devices()? {
        match Device::new(&physical, DeviceOptions::default()) {
            Ok(device) => return Ok(device),
            Err(why) => refused += &format!("\n{why}"),
        }
    }
    Err(format!("no Vulkan device meets the runtime's floor:{refused}").into())
}

/// The elements of `buffer`, a Shared buffer of [`COUNT`] floats.
///
/// # Safety
///
/// No GPU work that writes the buffer is running, and no other slice of its elements is alive.
unsafe fn elements(buffer: &mut Buffer) -> &mut [f32] {
    let contents = buffer.contents().expect("a Shared buffer has contents");
    // SAFETY: the buffer holds `COUNT` floats at an address aligned to 256 bytes, zeroed when it
    // was made; the caller answers for the rest.
    unsafe { std::slice::from_raw_parts_mut(contents.as_ptr().cast(), COUNT) }
}

pub fn main() -> Result<(), Box<dyn Error>> {
    let instance = Instance::new(&[])?;
    let device = first_device(&instance)?;

    // `newLibraryWithData:` and `newFunctionWithName:`, then the pipeline state. The kernel uses no
    // sampler, so there is no index to give for one.
    let package = std::env::var_os("CARGO_MANIFEST_DIR");
    let package = package.unwrap_or_else(|| env!("CARGO_MANIFEST_DIR").into());
    let air = "../metal2vulkan-validation/fixtures/public/guide/add_arrays.air";
    let library = Library::parse(&std::fs::read(Path::new(&package).join(air))?)?;
    let function = FunctionDescriptor::new(library.function("add_arrays")?);
    let descriptor = ComputePipelineDescriptor::new(StageSource::Function(function));
    let state = device.new_compute_pipeline_state(&descriptor, |_samplers| Ok(Vec::new()))?;

    // Three buffers in one block of Shared memory. The caller chooses where each one lies.
    let length = (COUNT * size_of::<f32>()) as u64;
    let place = device.heap_buffer_size_and_align(length, 0);
    let stride = place.size.next_multiple_of(place.align);
    let block = device.take_block(MemoryClass::Shared, 3 * stride)?;
    let new_buffer = |at: u64| device.new_buffer(block.id, at * stride, length, Some(0));
    let (mut a, mut b, mut sum) = (new_buffer(0)?, new_buffer(1)?, new_buffer(2)?);
    for (buffer, scale) in [(&mut a, 1.0), (&mut b, 2.0)] {
        // SAFETY: no GPU work uses the buffer yet, and no other slice of it is alive.
        let elements = unsafe { elements(buffer) };
        for (i, element) in elements.iter_mut().enumerate() {
            *element = scale * i as f32;
        }
    }

    // One command buffer with one dispatch: a thread for each element.
    let queue = device.new_command_queue(64)?;
    let commands = queue.command_buffer()?;
    let mut encoder = commands.compute_command_encoder(DispatchType::Serial)?;
    encoder.set_compute_pipeline_state(&state)?;
    for (index, buffer) in [&a, &b, &sum].into_iter().enumerate() {
        encoder.set_buffer(Some(buffer), 0, index as u32)?;
    }
    let width = state.thread_execution_width();
    encoder.dispatch_threads([COUNT as u32, 1, 1], [width, 1, 1])?;
    encoder.end_encoding();
    commands.commit()?;
    commands.wait_until_completed()?;
    if commands.status() != CommandBufferStatus::Completed {
        return Err(format!("the command buffer failed: {:?}", commands.error()).into());
    }

    // SAFETY: the one command buffer that wrote the buffer has completed; no other slice is alive.
    let sum = unsafe { elements(&mut sum) };
    for (i, &value) in sum.iter().enumerate() {
        assert_eq!(value, 3.0 * i as f32, "element {i}");
    }
    println!("added {COUNT} elements: the last is {}", sum[COUNT - 1]);
    Ok(())
}
