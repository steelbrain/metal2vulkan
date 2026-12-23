mod candidate_batch;
mod candidate_common;

use metal2vulkan_validation::gpu::DeviceType;
use std::path::PathBuf;

fn main() {
    // Every pipeline this process or a run it starts creates compiles cold, so the ceiling times a
    // compile, not a hit in the driver's disk cache.
    metal2vulkan_validation::budgets::turn_driver_shader_caches_off();
    // The batch modes run this executable once per case and --capture-formats writes a venue
    // profile's format supplement; every other invocation, the workers' included, is the
    // single-case executor.
    let mut args = std::env::args().skip(1);
    if args.next().as_deref() == Some("--capture-formats") {
        if let Err(error) = capture_formats(args.collect()) {
            eprintln!("corpus-vulkan --capture-formats: {error}");
            std::process::exit(1);
        }
        return;
    }
    if !candidate_batch::serve() {
        candidate_common::main();
    }
}

const CAPTURE_USAGE: &str =
    "usage: corpus-vulkan --capture-formats OUT.json --device-type cpu|gpu\n\
Writes the VkFormatProperties3 supplement of a venue profile's `vulkaninfo --json` capture:\n\
the identity of the device a venue run on this host selects, and the three\n\
VkFormatFeatureFlags2 masks of every format the pinned registry names that it exposes, for\n\
scripts/regen-device-profiles --formats NAME=OUT.json. Physical-device queries only.";

/// The `OUT` and `--device-type` arguments of `--capture-formats`.
fn out_and_device_type(args: Vec<String>) -> Result<(PathBuf, DeviceType), String> {
    let mut out = None;
    let mut device_type = None;
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--device-type" => {
                let value = args.next().ok_or("--device-type requires a value")?;
                device_type = Some(DeviceType::parse(&value)?);
            }
            "-h" | "--help" => {
                println!("{CAPTURE_USAGE}");
                std::process::exit(0);
            }
            _ if out.is_none() && !arg.starts_with('-') => out = Some(PathBuf::from(arg)),
            _ => return Err(format!("unknown argument {arg:?}\n{CAPTURE_USAGE}")),
        }
    }
    let out = out.ok_or_else(|| format!("OUT is required\n{CAPTURE_USAGE}"))?;
    let device_type =
        device_type.ok_or_else(|| format!("--device-type is required\n{CAPTURE_USAGE}"))?;
    Ok((out, device_type))
}

/// `--capture-formats OUT --device-type cpu|gpu`.
fn capture_formats(args: Vec<String>) -> Result<(), String> {
    let (out, device_type) = out_and_device_type(args)?;
    let captured = metal2vulkan_validation::candidate::capture_formats(device_type)?;
    let text = serde_json::to_string_pretty(&captured)
        .map_err(|error| format!("serialize the capture: {error}"))?
        + "\n";
    std::fs::write(&out, &text).map_err(|error| format!("write {}: {error}", out.display()))?;
    let formats = captured["formats"]
        .as_object()
        .map_or(0, serde_json::Map::len);
    let supported = captured["formats"].as_object().map_or(0, |formats| {
        formats
            .values()
            .filter(|masks| {
                masks
                    .as_object()
                    .is_some_and(|masks| masks.values().any(|mask| mask.as_u64() != Some(0)))
            })
            .count()
    });
    println!(
        "captured {}: {formats} formats queried, {supported} with a feature, device {}",
        out.display(),
        captured["device"]
    );
    Ok(())
}
