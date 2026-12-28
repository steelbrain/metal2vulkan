//! The engine compute executor through the runtime (`metal2vulkan-runtime`).
//!
//! Every kernel case the engine maps runs here (`engine::run_on_context`), as a consumer runs it,
//! on the runtime's public API alone: its instance, the loader's first physical device of the
//! requested kind, a device with the default
//! options, a library and a function from the row's AIR with the case's constants and linked
//! functions, one compute pipeline state, one Shared buffer per bound buffer and per
//! argument-buffer buffer, each bound and argument-buffer texture and sampler as the Metal oracle
//! makes them (`runtime_textures`), each visible-function table the state makes as the oracle
//! makes it (`metal::platform::function_tables`: the case's size, each authored entry the handle of
//! its linked function, the others null), and one command buffer of one compute encoder and one
//! dispatch, waited for under the hang protocol, then read back. An argument buffer holds each
//! member's `gpuAddress` or `gpuResourceID` at its field, written into the owner's bytes before
//! the owner is made, as a program writes them (`engine::argument_buffers::owner_bytes`), and the
//! encoder uses each member buffer and texture for reading and writing (`useResource:usage:`), as
//! the oracle does.
//!
//! The process runs it under `VK_LAYER_KHRONOS_validation`, which the loader's and the layer's
//! own variables enable before the instance is made: core and synchronization validation, every
//! message reported, each error and warning written to the process's log, removed once read. A
//! device that lists no active validation tool fails the run; so does any message in the log once
//! the device is gone. A process
//! restricted to a committed profile (`--profiles-layer P`) also stacks `VK_LAYER_KHRONOS_profiles`
//! below it, through the loader's variable and the layer's own, and runs only on a device that
//! reports exactly P (`runtime_restriction`).
//!
//! The pipeline's make (`new_compute_pipeline_state`) is held to the per-attempt ceilings: its
//! peak live allocations to 500 MiB (`worker::alloc::bounded`: an allocation past it ends the
//! process) and its wall time to 20 s. The driver's creation of its pipelines is held to the
//! case's bound (`budgets::creation_within`). Every pipeline the dispatch runs is made before the
//! submission (`ComputePipelineState::prepare_dispatch`).
//!
//! The row records what the runtime answers: the state's precision notes and the runtime's
//! fingerprint (`engine::runtime_fingerprint`): the runtime keeps its modules to itself. Its
//! census's strategies are the float reductions the case's AIR calls (`check::interface::float_reductions`),
//! which bound `PrecisionNote::ReductionOrder` per operation, as the translator's census of the
//! same operations does.
//!
//! An out-of-bounds case's facts are the modules' the state may dispatch, read before the state is
//! made (`runtime_bounds`). Each guarded target (`out_of_bounds::guarded`: a buffer, an argument
//! buffer's, or a texture buffer, whose texture is made over the buffer at offset 0) is a buffer
//! at a 256-byte boundary of a Shared block of its own, between a front guard of the target's
//! declared reach before it and a back guard of its reach after, each at least
//! `guards::MIN_GUARD` bytes, filled with `GUARD_FILL` and read back through a buffer over the
//! whole block once the dispatch has retired.

use super::runtime_restriction::{self, Layered};
use super::{runtime_bounds, runtime_textures};
use crate::budgets::CreationClock;
use crate::candidate::device_facts::{ActiveTool, RECORDED_LAYERS};
use crate::candidate::engine::argument_buffers::{self, FieldKey};
use crate::candidate::engine::guards::{self, GuardReach, MIN_GUARD};
use crate::candidate::engine::{
    product_refusal, runtime_fingerprint, select_range, ComputeCase, ComputeRun, FunctionOutput,
    LinkedModule, RefusedOn, RunAttempt, RuntimeKernel,
};
use crate::case::out_of_bounds::OutOfBoundsResource;
use crate::case::Stage;
use crate::check::admission::{ExecutorError, NotSupported};
use crate::coverage::{ExecutedCensus, ExecutionClass, HostClass, ModuleCensus};
use crate::executor_contract::out_of_bounds::GUARD_FILL;
use crate::gpu::wait::new_runtime::{wait_until_retired, Retired};
use crate::gpu::wait::{with_submission_label, SubmissionBackend, SubmissionLabel};
use crate::gpu::DeviceType;
use crate::hash::sha256_bytes;
use crate::library_module::ResolvedFunctionTable;
use crate::literal::LiteralTexture;
use crate::observation::TRANSLATOR_FINGERPRINT;
use ash::vk;
use metal2vulkan::library::{FunctionConstantValues, Library};
use metal2vulkan::pipeline::{
    ComputePipelineDescriptor, FunctionDescriptor, LinkedFunction, NumberedSampler, StageSource,
};
use metal2vulkan_runtime as rt;
use std::collections::BTreeMap;
use std::ffi::CStr;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// The executor a row's environment names.
const EXECUTOR: &str = "runtime-compute";

/// The validation layer.
pub(super) const VALIDATION_LAYER: &str = "VK_LAYER_KHRONOS_validation";

/// How long the run waits for the runtime's device to tear down once its last handle is gone,
/// before the validation log is read.
const TEARDOWN: Duration = Duration::from_secs(60);

/// Run `case`, whose kernel and buffers are `kernel`'s, through the runtime on the device of
/// `device_type`, as the module documentation says. Every refusal the runtime types is typed: the
/// translator's refusal of the kernel as the product's ([`product_refusal`]), named with the
/// device it opened. A known gap of the runtime fails the run: the case's structure classified it
/// as one the runtime runs. Every other error, and any validation message, fails it.
pub fn execute_runtime(
    device_type: DeviceType,
    case_id: &str,
    case: &ComputeCase,
    kernel: RuntimeKernel<'_>,
) -> RunAttempt {
    under_validation(|| {
        attempt_on(device_type, EXECUTOR, |device, identity, environment| {
            run(
                device,
                device_type,
                case_id,
                case,
                &kernel,
                identity,
                environment,
            )
        })
    })
}

/// The attempt `on` makes, under the validation layer ([`validated`]). Any message the layer
/// logged fails the attempt.
pub(super) fn under_validation(on: impl FnOnce() -> Result<RunAttempt, String>) -> RunAttempt {
    let (attempt, messages) = validated(|| match on() {
        Ok(attempt) => attempt,
        Err(error) => RunAttempt::of(Err(ExecutorError::Failed(error))),
    });
    match messages {
        Some(messages) => {
            let ran = match &attempt.result {
                Ok(_) => String::new(),
                Err(error) => format!(" (the run also failed: {error})"),
            };
            RunAttempt::of(Err(ExecutorError::Failed(format!(
                "{VALIDATION_LAYER} reported messages; the run is not evidence{ran}: {}",
                crate::engine::bounded_detail(&messages)
            ))))
        }
        None => attempt,
    }
}

/// What `on` returns, run under the validation layer, and the messages the layer logged while it
/// ran, if any ([`LayerOn`]). The layer's variables are put back as they were once `on` returns, so
/// an instance the process makes after it (`corpus-pipeline`'s Vulkan context for its next render
/// row) reads none of them.
pub(crate) fn validated<T>(on: impl FnOnce() -> T) -> (T, Option<String>) {
    let layered = LayerOn::on();
    let value = on();
    (value, layered.messages())
}

/// The validation layer's variables ([`validate_process`]) over every instance this process makes
/// while it lives, dropped, back as they were. One at a time in a process: the variables are the
/// process's.
pub(super) struct LayerVariables(Vec<(&'static str, Option<std::ffi::OsString>)>);

impl LayerVariables {
    /// The variables set, the layer's messages logged to `log`.
    pub(super) fn set(log: &Path) -> LayerVariables {
        let before = (VALIDATION_VARIABLES.iter())
            .map(|&name| (name, std::env::var_os(name)))
            .collect();
        validate_process(log);
        LayerVariables(before)
    }
}

impl Drop for LayerVariables {
    fn drop(&mut self) {
        for (name, value) in &self.0 {
            match value {
                Some(value) => std::env::set_var(name, value),
                None => std::env::remove_var(name),
            }
        }
    }
}

/// The validation layer over every instance this process makes while it lives
/// ([`LayerVariables`]), its messages logged to the process's one log ([`validation_log`]), a log
/// of an earlier run gone first, so the layer writes there whether it reads its variables at each
/// instance or once. Dropped, it removes the log.
pub(crate) struct LayerOn {
    _variables: LayerVariables,
    log: PathBuf,
}

impl LayerOn {
    pub(crate) fn on() -> LayerOn {
        let log = validation_log();
        let _ = std::fs::remove_file(&log);
        LayerOn {
            _variables: LayerVariables::set(&log),
            log,
        }
    }

    /// The messages the layer has logged so far, if any.
    pub(crate) fn messages(&self) -> Option<String> {
        let messages = std::fs::read_to_string(&self.log).ok();
        messages.filter(|messages| !messages.trim().is_empty())
    }
}

impl Drop for LayerOn {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.log);
    }
}

/// The one path this process's validation layer logs to.
pub(super) fn validation_log() -> PathBuf {
    std::env::temp_dir().join(format!(
        "metal2vulkan-validation-runtime-{}.log",
        std::process::id()
    ))
}

/// Enable the validation layer for this process's next instance, through the loader's and the
/// layer's variables (`docs/VALIDATION.md`), its messages logged to `log`: the loader and the
/// layer read them when an instance is made. A device worker makes one instance at a time, on
/// this thread, and no other thread reads the environment.
fn validate_process(log: &Path) {
    let values = [
        VALIDATION_LAYER,
        "error,warn",
        "VK_DBG_LAYER_ACTION_LOG_MSG",
        "true",
        "false",
    ];
    for (name, value) in VALIDATION_VARIABLES.iter().zip(values) {
        std::env::set_var(name, value);
    }
    std::env::set_var(VALIDATION_LOG_VARIABLE, log);
}

/// The variables [`validate_process`] sets, its log's last ([`VALIDATION_LOG_VARIABLE`]).
const VALIDATION_VARIABLES: [&str; 6] = [
    "VK_INSTANCE_LAYERS",
    "VK_KHRONOS_VALIDATION_REPORT_FLAGS",
    "VK_KHRONOS_VALIDATION_DEBUG_ACTION",
    "VK_KHRONOS_VALIDATION_VALIDATE_SYNC",
    "VK_KHRONOS_VALIDATION_ENABLE_MESSAGE_LIMIT",
    VALIDATION_LOG_VARIABLE,
];

/// The variable naming the file the validation layer logs its messages to.
const VALIDATION_LOG_VARIABLE: &str = "VK_KHRONOS_VALIDATION_LOG_FILENAME";

/// The attempt of `run` on the device of `device_type` for `executor`, every object of it gone
/// before this returns, and the runtime's device torn down; a refusal names the device it opened.
/// Under a profiles-layer restriction the device is restricted to the profile
/// (`runtime_restriction`), and one that lacks what the profile states is a typed refusal before
/// anything runs. `Err` where no device of the kind opens under the layers.
pub(super) fn attempt_on(
    device_type: DeviceType,
    executor: &'static str,
    run: impl FnOnce(&rt::Device, &Identity, &serde_json::Value) -> Result<ComputeRun, ExecutorError>,
) -> Result<RunAttempt, String> {
    if device_type == DeviceType::Gpu {
        crate::gpu::tripwire::refuse_if_tripped()?;
    }
    let layered = match runtime_restriction::layered(device_type, executor)? {
        Ok(layered) => layered,
        Err(refused) => return Ok(refused.attempt()),
    };
    let attempt = |device: &rt::Device, identity: &Identity, environment: &serde_json::Value| {
        let result = run(device, identity, environment);
        let refused_on = matches!(result, Err(ExecutorError::NotSupported(_))).then(|| RefusedOn {
            environment: environment.clone(),
            translator_fingerprint: runtime_fingerprint(),
        });
        RunAttempt { result, refused_on }
    };
    layered.instance(|instance| opened(instance, device_type, executor, &layered, attempt))
}

/// `body` on the runtime's device of `device_type`, for a test that asks it for objects: opened and
/// torn down as [`attempt_on`]'s, under no profile and under the validation layer ([`validated`]).
/// `Err` where no such device opens, and where the layer logged a message.
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd), target_os = "linux"))]
pub(crate) fn on_runtime_device(
    device_type: DeviceType,
    body: impl FnOnce(&rt::Device),
) -> Result<(), String> {
    if device_type == DeviceType::Gpu {
        crate::gpu::tripwire::refuse_if_tripped()?;
    }
    let executor = "runtime-objects";
    let (opened, messages) = validated(|| {
        let Ok(layered) = runtime_restriction::layered(device_type, executor)? else {
            return Err("a profile restricts the device".into());
        };
        layered.instance(|instance| {
            opened(instance, device_type, executor, &layered, |device, _, _| {
                body(device)
            })
        })
    });
    match messages {
        Some(messages) => Err(format!("{VALIDATION_LAYER} reported messages: {messages}")),
        None => opened,
    }
}

/// `body` on the runtime's device of `device_type` from `instance`, made under `layered`, with the
/// identity and environment a row of `executor` records of it, every object of it gone before
/// this returns, and the device torn down. `Err` where no device of the kind opens under the
/// layers.
pub(super) fn opened<T>(
    instance: &rt::Instance,
    device_type: DeviceType,
    executor: &'static str,
    layered: &Layered,
    body: impl FnOnce(&rt::Device, &Identity, &serde_json::Value) -> T,
) -> Result<T, String> {
    let value = {
        let (device, identity, environment) =
            made_device(instance, device_type, executor, layered)?;
        body(&device, &identity, &environment)
    };
    torn_down(instance)?;
    Ok(value)
}

/// The runtime's device of `device_type` from `instance`, made under `layered`, with the identity
/// and environment a row of `executor` records of it. `Err` where no device of the kind opens
/// under the layers, or the validation layer is not active on it.
pub(super) fn made_device(
    instance: &rt::Instance,
    device_type: DeviceType,
    executor: &'static str,
    layered: &Layered,
) -> Result<(rt::Device, Identity, serde_json::Value), String> {
    let (physical, identity) = select(instance, device_type, layered.profile())?;
    let tools = runtime_restriction::tools_on(instance, &physical)?;
    if !tools.iter().any(|tool| tool.layer == VALIDATION_LAYER) {
        return Err(format!(
            "{} lists no active validation tool: the loader found no {VALIDATION_LAYER}, and a run \
             never proceeds without it",
            identity.device
        ));
    }
    layered.checked(instance, &physical, &tools)?;
    let environment = environment(&identity, &tools, executor, layered.record(&tools));
    let device = metal2vulkan_runtime::Device::new(&physical, rt::DeviceOptions::default())
        .map_err(|error| format!("the runtime's device on {}: {error}", identity.device))?;
    Ok((device, identity, environment))
}

/// `Ok` once every device made from `instance` is torn down, `Err` past [`TEARDOWN`].
pub(super) fn torn_down(instance: &rt::Instance) -> Result<(), String> {
    if instance.wait_until_devices_torn_down(TEARDOWN) {
        return Ok(());
    }
    Err(format!(
        "the runtime's device did not tear down within {} s",
        TEARDOWN.as_secs()
    ))
}

/// What a row records of the device that ran it.
pub(super) struct Identity {
    device: String,
    device_id: u32,
    vendor_id: u32,
    driver_version: u32,
    api_version: u32,
    device_type: vk::PhysicalDeviceType,
    driver_id: i32,
    driver_name: String,
    driver_info: String,
    /// The committed profile the profiles layer restricts the device to, if any.
    restricted_to: Option<String>,
}

/// The loader's first physical device of `device_type`'s kind: a CPU implementation for a CPU run, a discrete, integrated or virtual GPU for a
/// GPU run, never one for the other; its identity records the profile `restricted_to`.
pub(super) fn select(
    instance: &rt::Instance,
    device_type: DeviceType,
    restricted_to: Option<&str>,
) -> Result<(rt::PhysicalDevice, Identity), String> {
    let (_, vk_instance) = instance.raw();
    let physical_devices = instance
        .physical_devices()
        .map_err(|error| format!("the runtime's physical devices: {error}"))?;
    for physical in physical_devices {
        let mut driver = vk::PhysicalDeviceDriverProperties::default();
        let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
        // SAFETY: `physical` is one of the instance's physical devices, the instance is live and
        // at the floor's version, which has `vkGetPhysicalDeviceProperties2`.
        unsafe { vk_instance.get_physical_device_properties2(physical.raw(), &mut properties) };
        let device = properties.properties;
        let text = |name: Result<&CStr, std::ffi::FromBytesUntilNulError>| {
            name.map_or_else(
                |_| String::new(),
                |name| name.to_string_lossy().into_owned(),
            )
        };
        let kind = match device_type {
            DeviceType::Cpu => device.device_type == vk::PhysicalDeviceType::CPU,
            DeviceType::Gpu => matches!(
                device.device_type,
                vk::PhysicalDeviceType::DISCRETE_GPU
                    | vk::PhysicalDeviceType::INTEGRATED_GPU
                    | vk::PhysicalDeviceType::VIRTUAL_GPU
            ),
        };
        if !kind {
            continue;
        }
        let identity = Identity {
            device: text(device.device_name_as_c_str()),
            device_id: device.device_id,
            vendor_id: device.vendor_id,
            driver_version: device.driver_version,
            api_version: device.api_version,
            device_type: device.device_type,
            driver_id: driver.driver_id.as_raw(),
            driver_name: text(driver.driver_name_as_c_str()),
            driver_info: text(driver.driver_info_as_c_str()),
            restricted_to: restricted_to.map(str::to_owned),
        };
        return Ok((physical, identity));
    }
    Err(format!(
        "no {device_type:?} device: the runtime's instance lists none of that kind, and another \
         kind is never substituted"
    ))
}

/// The environment of a row of `executor` on the device `identity` names, with the tools active
/// on it: its identity, the executor, the validation it
/// ran under, and the profiles layer's record (`runtime_restriction::Layered::record`).
pub(super) fn environment(
    identity: &Identity,
    tools: &[ActiveTool],
    executor: &str,
    profiles_layer: serde_json::Value,
) -> serde_json::Value {
    serde_json::json!({
        "device": identity.device,
        "device_id": identity.device_id,
        "vendor_id": identity.vendor_id,
        "driver_version": identity.driver_version,
        "api_version": identity.api_version,
        "driver_id": identity.driver_id,
        "driver_name": identity.driver_name,
        "driver_info": identity.driver_info,
        "architecture": std::env::consts::ARCH,
        "os": std::env::consts::OS,
        "tools": tools,
        "executor": executor,
        "layers": RECORDED_LAYERS,
        "synchronization_validation": true,
        "profiles_layer": profiles_layer,
    })
}

/// The runtime's `error` as the executor's: the translator's refusal as the product's, a pixel
/// format the runtime makes no image of on this device, a sample count it makes no texture of
/// (`Limit::TextureSamples`, from the image format query) and an object or mesh threadgroup within
/// Metal's maximum and past the state's on this device (`Limit::MeshThreadgroupThreads`, from the
/// stage's Vulkan work-group limits) as the device's (`NotEnabled`), every other error a failure
/// ([`execute_runtime`]).
pub(super) fn runtime_error(what: &str, error: rt::Error) -> ExecutorError {
    match error {
        rt::Error::Translation { error, .. } => product_refusal(&error),
        rt::Error::Unsupported(gap @ rt::Gap::TextureFormat { .. }) => {
            ExecutorError::NotSupported(NotSupported::NotEnabled(vec![format!("{what}: {gap}")]))
        }
        rt::Error::Limit(
            limit @ (rt::Limit::TextureSamples { .. } | rt::Limit::MeshThreadgroupThreads { .. }),
        ) => {
            ExecutorError::NotSupported(NotSupported::NotEnabled(vec![format!("{what}: {limit}")]))
        }
        rt::Error::Unsupported(gap) => ExecutorError::Failed(format!(
            "{what}: the runtime refused a case its structure classifies as one it runs \
             ({gap:?})"
        )),
        error => ExecutorError::Failed(format!("{what}: {error}")),
    }
}

/// The bytes `output` selects of what one function bound, once the work that wrote it has retired:
/// a range of a buffer of its `buffers` or argument-buffer `members`, or a region of a texture of
/// `bound`, read back as the oracle reads one, whose literal is in `textures` or
/// `member_textures`.
pub(super) fn observed(
    output: FunctionOutput,
    (buffers, members, bound): (
        &BTreeMap<u32, Placed>,
        &BTreeMap<FieldKey, Placed>,
        &runtime_textures::Bound,
    ),
    (textures, member_textures): (
        &BTreeMap<u32, LiteralTexture>,
        &BTreeMap<FieldKey, LiteralTexture>,
    ),
) -> Result<Vec<u8>, ExecutorError> {
    let absent = |what: &str| ExecutorError::Failed(format!("output {what} is not bound"));
    let range = |what: String, placed: Option<&Placed>, offset, length| {
        let bytes = placed.ok_or_else(|| absent(&what))?.bytes();
        select_range(&bytes, offset, length, &what).map_err(ExecutorError::Failed)
    };
    let region = |what: String, made, literal, origin, dimensions| match (made, literal) {
        (Some(made), Some(literal)) => {
            runtime_textures::read_back(made, literal, origin, dimensions, runtime_error)
        }
        _ => Err(absent(&what)),
    };
    match output {
        FunctionOutput::None => Ok(Vec::new()),
        FunctionOutput::Buffer {
            binding,
            offset,
            length,
        } => {
            let what = format!("buffer {binding}");
            range(what, buffers.get(&binding), offset, length)
        }
        FunctionOutput::ArgumentBufferBuffer {
            owner,
            field_offset,
            offset,
            length,
        } => {
            let what = format!("argument-buffer buffer {owner}+{field_offset}");
            range(what, members.get(&(owner, field_offset)), offset, length)
        }
        FunctionOutput::Texture {
            binding,
            origin,
            dimensions,
        } => region(
            format!("texture {binding}"),
            bound.textures.get(&binding),
            textures.get(&binding),
            origin,
            dimensions,
        ),
        FunctionOutput::ArgumentBufferTexture {
            owner,
            field_offset,
            origin,
            dimensions,
        } => {
            let key = (owner, field_offset);
            region(
                format!("argument-buffer texture {owner}+{field_offset}"),
                bound.members.get(&key),
                member_textures.get(&key),
                origin,
                dimensions,
            )
        }
    }
}

/// Make `case`'s pipeline state on `device`, bind its buffers, dispatch it once, wait, and read
/// its output back.
fn run(
    device: &rt::Device,
    device_type: DeviceType,
    case_id: &str,
    case: &ComputeCase,
    kernel: &RuntimeKernel<'_>,
    identity: &Identity,
    environment: &serde_json::Value,
) -> Result<ComputeRun, ExecutorError> {
    let _grant = sampler_grant(device)?;
    let descriptor = descriptor(case, kernel)?;
    // How the modules the state may dispatch contain each out-of-bounds target, decided before
    // anything is made or submitted.
    let out_of_bounds = runtime_bounds::contained(device, case, &descriptor)?;
    let (dispatch, threads_per_group) = case.runtime_dispatch()?;
    let lengths: Vec<(u32, u32)> = case
        .threadgroup_lengths
        .iter()
        .map(|(&index, &length)| (index, length))
        .collect();
    let before = device.counters().metrics().pipeline_creation_nanos;
    let clock = CreationClock::start();
    let state = made_within(|numbered| {
        device.new_compute_pipeline_state(&descriptor, |samplers| numbered(samplers))
    })?;
    // Every pipeline the dispatch runs, made before anything is submitted, at the imageblock
    // size the run sets, or Metal's 1 by 1 where it sets none.
    let imageblock = case.imageblock.unwrap_or([1, 1]);
    state
        .prepare_dispatch(dispatch, threads_per_group, &lengths, imageblock)
        .map_err(|error| ExecutorError::Failed(format!("the dispatch's pipeline: {error}")))?;
    let created = device
        .counters()
        .metrics()
        .pipeline_creation_nanos
        .saturating_sub(before);
    crate::budgets::creation_within(
        "the case's pipelines",
        clock.within(Duration::from_nanos(created)),
        case.creation_bound,
    )
    .map_err(ExecutorError::Failed)?;
    let tables = function_tables(
        kernel.tables,
        kernel.linked,
        &case.constants,
        |descriptor| state.new_visible_function_table(descriptor),
        |function| state.function_handle(function),
    )?;
    let members = case
        .argument_buffer_buffers
        .iter()
        .map(|(&(owner, field), bytes)| {
            let what = format!("argument-buffer buffer {owner}+{field}");
            let reach = guards::embedded_guard_reach(case, (owner, field));
            Ok(((owner, field), Placed::within(device, &what, bytes, reach)?))
        })
        .collect::<Result<BTreeMap<FieldKey, Placed>, ExecutorError>>()?;
    let bound = runtime_textures::make(
        device,
        device_type,
        &runtime_textures::Wanted::of_kernel(case, kernel),
        &mut runtime_textures::Indices::new(),
        runtime_error,
    )?;
    let mut words = bound.words();
    words.extend(
        members
            .iter()
            .map(|(&key, placed)| (key, placed.buffer.gpu_address())),
    );
    let buffers = kernel
        .buffers
        .keys()
        .map(|&index| {
            let bytes = argument_buffers::owner_bytes(kernel.buffers, index, &words)
                .map_err(ExecutorError::Failed)?;
            let what = format!("buffer {index}");
            let reach = guards::guard_reach(case, index);
            Ok((index, Placed::within(device, &what, &bytes, reach)?))
        })
        .collect::<Result<BTreeMap<u32, Placed>, ExecutorError>>()?;
    let label = SubmissionLabel {
        case_id: case_id.into(),
        module_sha256: sha256_bytes(kernel.bitcode),
    };
    let levels = device.counters().metrics().level_field_commands;
    with_submission_label(label, || {
        dispatched(
            device,
            device_type,
            &state,
            (&buffers, &members, &bound, &tables),
            case,
            (dispatch, threads_per_group),
        )
    })?;
    // The evidence that the dispatch pushed a storage texture's level fields
    // (`Metrics::level_field_commands`), which nothing in the row reads.
    let levels = device.counters().metrics().level_field_commands - levels;
    if levels > 0 {
        eprintln!("level fields: {case_id}: {levels} dispatches pushed a texture's level fields");
    }
    let output = observed(
        case.output,
        (&buffers, &members, &bound),
        (&case.textures, &case.argument_buffer_textures),
    )?;
    // What the dispatch changed around each guarded target.
    let escaped: BTreeMap<OutOfBoundsResource, u64> = (buffers.iter())
        .filter_map(|(&index, placed)| {
            Some((guards::buffer_resource(case, index), placed.escaped()?))
        })
        .chain(members.iter().filter_map(|(&(owner, field), placed)| {
            let resource = OutOfBoundsResource::ArgumentBufferBuffer {
                buffer_binding: owner,
                field_offset: field,
            };
            Some((resource, placed.escaped()?))
        }))
        .chain(bound.texel_guards.iter().filter_map(|(&binding, placed)| {
            Some((OutOfBoundsResource::Texture { binding }, placed.escaped()?))
        }))
        .collect();
    let mut run = ran(
        identity,
        environment,
        output,
        ModuleCensus {
            stage: Stage::Kernel,
            strategies: kernel
                .reductions
                .iter()
                .map(|&name| name.to_owned())
                .collect(),
            precision: state.precision_notes().into_iter().collect(),
        },
    );
    run.census.out_of_bounds = out_of_bounds.map(|facts| guards::with_escaped(facts, &escaped));
    Ok(run)
}

/// The row of a run on the device `identity` names that read `output`, with `module`'s census:
/// what the runtime answers (the module documentation), under the identity's restriction.
pub(super) fn ran(
    identity: &Identity,
    environment: &serde_json::Value,
    output: Vec<u8>,
    module: ModuleCensus,
) -> ComputeRun {
    let census = ExecutedCensus {
        out_of_bounds: None,
        device: Some(execution_class(identity)),
        product: TRANSLATOR_FINGERPRINT.into(),
        restricted_to: identity.restricted_to.clone(),
        modules: vec![module],
        output_words: None,
    };
    ComputeRun {
        output,
        translator_fingerprint: runtime_fingerprint(),
        environment: environment.clone(),
        comparison: census.comparison_class(),
        census,
    }
}

/// The class of the device `identity` names.
fn execution_class(identity: &Identity) -> ExecutionClass {
    match identity.device_type {
        vk::PhysicalDeviceType::CPU => ExecutionClass::CpuIcd,
        _ => ExecutionClass::Host(HostClass(metal2vulkan::vk::DriverId::from_raw(
            identity.driver_id,
        ))),
    }
}

/// The run's grant of the device's whole sampler range. Each constexpr sampler a pipeline
/// numbers takes an index of it from its bottom, one per state words, as Metal gives equal
/// samplers one ID; a read's or a write's takes nothing at its index ([`made_within`]). Each
/// sampler the run makes takes one from its top (`runtime_textures`).
pub(super) fn sampler_grant(device: &rt::Device) -> Result<rt::IndexGrant, ExecutorError> {
    let range = rt::IndexClass::Sampler.range();
    device
        .grant_indices(
            rt::IndexClass::Sampler,
            range.start,
            range.end - range.start,
        )
        .map_err(|error| runtime_error("grant the sampler indices", error))
}

/// Each of `tables`, by Metal buffer index, made of a pipeline state as the Metal oracle makes it
/// (`metal::platform::function_tables`): `newVisibleFunctionTableWithDescriptor:` of the table's
/// size (`new_table`), and `setFunction:atIndex:` of each authored entry with the handle of its
/// linked function (`function_handle`), a function of `linked_modules` made with `constants` as the
/// state links it; an entry the case does not author stays null. Each linked module is decoded
/// once.
pub(super) fn function_tables(
    tables: &[ResolvedFunctionTable],
    linked_modules: &[LinkedModule],
    constants: &FunctionConstantValues,
    new_table: impl Fn(
        &rt::VisibleFunctionTableDescriptor,
    ) -> Result<rt::VisibleFunctionTable, rt::Error>,
    function_handle: impl Fn(&LinkedFunction) -> Option<rt::FunctionHandle>,
) -> Result<Vec<(u32, rt::VisibleFunctionTable)>, ExecutorError> {
    let mut libraries: BTreeMap<&str, Library> = BTreeMap::new();
    let mut bound = Vec::new();
    for table in tables {
        let descriptor = rt::VisibleFunctionTableDescriptor::new(u64::from(table.size));
        let made = new_table(&descriptor)
            .map_err(|error| runtime_error("a visible-function table", error))?;
        for entry in &table.entries {
            let sha = entry.module.module_sha256.as_str();
            let library = match libraries.entry(sha) {
                std::collections::btree_map::Entry::Occupied(found) => found.into_mut(),
                std::collections::btree_map::Entry::Vacant(slot) => {
                    let module = (linked_modules.iter())
                        .find(|module| module.module_sha256 == sha)
                        .ok_or_else(|| {
                            ExecutorError::Failed(format!(
                                "table {} entry {} names module {sha}, which the function does \
                                 not link",
                                table.binding, entry.index
                            ))
                        })?;
                    slot.insert(
                        Library::from_air(&module.bitcode)
                            .map_err(|error| product_refusal(&error))?,
                    )
                }
            };
            let function =
                (library.function(&entry.function)).map_err(|error| product_refusal(&error))?;
            let linked = LinkedFunction::new(function).with_constants(constants.clone());
            let handle = function_handle(&linked).ok_or_else(|| {
                ExecutorError::Failed(format!(
                    "the state answers no handle for linked function {}",
                    entry.function
                ))
            })?;
            (made.set_function(Some(handle), entry.index))
                .map_err(|error| runtime_error("a visible-function table's entry", error))?;
        }
        bound.push((table.binding, made));
    }
    Ok(bound)
}

/// The case's `MTLComputePipelineDescriptor` as the Metal oracle makes it
/// (`metal::platform::pipelines`): its kernel from the row's library, specialized with the case's
/// constants (`newFunctionWithName:constantValues:`), linking each function of the modules it
/// links, each made with the same constants (`acceptance::linked_functions`).
fn descriptor(
    case: &ComputeCase,
    kernel: &RuntimeKernel<'_>,
) -> Result<ComputePipelineDescriptor, ExecutorError> {
    let function = Library::from_air(kernel.bitcode)
        .and_then(|library| library.function(&case.entry))
        .map_err(|error| product_refusal(&error))?;
    let libraries: Vec<&[u8]> = kernel
        .linked
        .iter()
        .map(|module| module.bitcode.as_slice())
        .collect();
    let linked: Vec<crate::acceptance::LinkedLibrary> = kernel
        .linked
        .iter()
        .map(|module| module.library.clone())
        .collect();
    let linked = crate::acceptance::linked_functions(&libraries, &linked, &case.constants)
        .map_err(|error| product_refusal(&error))?;
    let mut function = FunctionDescriptor::new(function)
        .with_specialized(true)
        .with_linked(linked);
    function.constants = case.constants.clone();
    let mut descriptor = ComputePipelineDescriptor::new(StageSource::Function(function));
    // The stage-input descriptor the oracle's `MTLComputePipelineDescriptor` holds.
    descriptor.stage_input = case.stage_input.clone();
    Ok(descriptor)
}

/// The pipeline state `make` makes, within the per-attempt ceilings ([`within_ceilings`]), the
/// runtime's refusal of it as the executor's ([`runtime_error`]).
pub(super) fn made_within<T>(
    make: impl FnOnce(
        &mut dyn FnMut(&[NumberedSampler]) -> Result<Vec<u32>, rt::Error>,
    ) -> Result<T, rt::Error>,
) -> Result<T, ExecutorError> {
    within_ceilings(make)
        .map_err(ExecutorError::Failed)?
        .map_err(|error| runtime_error("the pipeline's make", error))
}

/// What `make` answers, within the per-attempt ceilings: its peak live allocations within 500 MiB
/// (an allocation past it ends the process), its wall time within 20 s, either past it the outer
/// `Err`. `make` numbers the state's samplers with the function it is given: each constexpr
/// sampler at an index of the run's grant from its bottom ([`sampler_grant`]), one per state
/// words, and a read's or a write's at nothing; a sampler of another kind is the outer `Err`
/// once the make returns.
pub(super) fn within_ceilings<T>(
    make: impl FnOnce(
        &mut dyn FnMut(&[NumberedSampler]) -> Result<Vec<u32>, rt::Error>,
    ) -> Result<T, rt::Error>,
) -> Result<Result<T, rt::Error>, String> {
    if !crate::worker::alloc::installed() {
        return Err(
            "the counting allocator is not installed: the pipeline's make cannot be held to its \
             memory ceiling"
                .into(),
        );
    }
    let mut constexprs: BTreeMap<[u64; 2], u32> = BTreeMap::new();
    let first = rt::IndexClass::Sampler.range().start;
    // A numbered sampler of a kind this run does not know fails it, once the make returns.
    let mut unknown = None;
    let mut numbered = |samplers: &[NumberedSampler]| {
        let ids = samplers.iter().map(|sampler| match sampler {
            NumberedSampler::Constexpr(words) => {
                let next = first + constexprs.len() as u32;
                *constexprs.entry(*words).or_insert(next)
            }
            NumberedSampler::Read | NumberedSampler::Write => 0,
            other => {
                unknown = Some(format!("{other:?}"));
                0
            }
        });
        Ok::<Vec<u32>, rt::Error>(ids.collect())
    };
    let started = Instant::now();
    let (made, peak) =
        crate::worker::alloc::bounded(crate::worker::MEMORY_LIMIT_BYTES, || make(&mut numbered));
    let took = started.elapsed();
    if took > crate::worker::DEADLINE {
        return Err(format!(
            "the pipeline's make took {} ms, past the {} s ceiling (peak live allocations {} \
             bytes)",
            took.as_millis(),
            crate::worker::DEADLINE.as_secs(),
            peak.unwrap_or(0)
        ));
    }
    let made = match made {
        Ok(made) => made,
        Err(error) => return Ok(Err(error)),
    };
    match unknown {
        Some(sampler) => Err(format!(
            "the pipeline numbers a sampler of a kind a run through the runtime does not know: \
             {sampler}"
        )),
        None => Ok(Ok(made)),
    }
}

/// A buffer of the run: a Shared block of its own, and the buffer over it holding the bytes,
/// between guards where it is a guarded out-of-bounds target (the module documentation).
pub(super) struct Placed {
    pub(super) buffer: rt::Buffer,
    guard: Option<Guard>,
    _block: rt::Block,
}

/// The guards of a guarded buffer: a buffer over its whole block, and where in it the guarded
/// buffer lies.
struct Guard {
    whole: rt::Buffer,
    start: usize,
    end: usize,
}

impl Placed {
    /// A Shared buffer holding `bytes`, `what` the case names it.
    pub(super) fn new(
        device: &rt::Device,
        what: &str,
        bytes: &[u8],
    ) -> Result<Placed, ExecutorError> {
        let length = bytes.len() as u64;
        let block = device
            .take_block(rt::MemoryClass::Shared, length)
            .map_err(|error| runtime_error(what, error))?;
        // Every byte is written below.
        let buffer = device
            .new_buffer(block.id, 0, length, None)
            .map_err(|error| runtime_error(what, error))?;
        let contents = buffer
            .contents()
            .ok_or_else(|| ExecutorError::Failed(format!("{what} has no contents")))?;
        // SAFETY: a Shared buffer's contents are its `length` bytes, mapped while it lives, and
        // nothing else writes them: no work names it yet.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), contents.as_ptr(), bytes.len());
        }
        Ok(Placed {
            buffer,
            guard: None,
            _block: block,
        })
    }

    /// [`Placed::new`], or, with `reach`, the buffer of a guarded target: at a 256-byte boundary
    /// of its block, a front guard of at least `reach.before` bytes before it and a back guard of
    /// at least `reach.after` past it, each at least [`MIN_GUARD`], every guard byte
    /// [`GUARD_FILL`].
    pub(super) fn within(
        device: &rt::Device,
        what: &str,
        bytes: &[u8],
        reach: Option<GuardReach>,
    ) -> Result<Placed, ExecutorError> {
        let Some(reach) = reach else {
            return Placed::new(device, what, bytes);
        };
        let length = bytes.len() as u64;
        // A buffer placed at the runtime's placement alignment meets every use it makes of it.
        let align = device.heap_buffer_size_and_align(length, 0).align;
        let start = u64::from(reach.before)
            .max(MIN_GUARD)
            .next_multiple_of(align);
        let total = start + length + u64::from(reach.after).max(MIN_GUARD);
        let block = device
            .take_block(rt::MemoryClass::Shared, total)
            .map_err(|error| runtime_error(what, error))?;
        let whole = device
            .new_buffer(block.id, 0, total, None)
            .map_err(|error| runtime_error(what, error))?;
        let buffer = device
            .new_buffer(block.id, start, length, None)
            .map_err(|error| runtime_error(what, error))?;
        let (Some(guards), Some(contents)) = (whole.contents(), buffer.contents()) else {
            return Err(ExecutorError::Failed(format!("{what} has no contents")));
        };
        // SAFETY: a Shared buffer's contents are its bytes, mapped while it lives, and nothing
        // else writes them: no work names either buffer yet. The guards are written first, then
        // the guarded buffer's bytes within them.
        unsafe {
            std::ptr::write_bytes(guards.as_ptr(), GUARD_FILL, total as usize);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), contents.as_ptr(), bytes.len());
        }
        Ok(Placed {
            buffer,
            guard: Some(Guard {
                whole,
                start: start as usize,
                end: (start + length) as usize,
            }),
            _block: block,
        })
    }

    /// The guard bytes the work that named a guarded buffer changed: those that no longer hold
    /// [`GUARD_FILL`]. `None` for a buffer without guards.
    pub(super) fn escaped(&self) -> Option<u64> {
        let guard = self.guard.as_ref()?;
        let contents = guard.whole.contents()?;
        let length = guard.whole.length() as usize;
        // SAFETY: as in `within`; the work that named the guarded buffer has retired.
        let bytes = unsafe { std::slice::from_raw_parts(contents.as_ptr(), length) };
        let changed = |bytes: &[u8]| bytes.iter().filter(|&&byte| byte != GUARD_FILL).count();
        Some((changed(&bytes[..guard.start]) + changed(&bytes[guard.end..])) as u64)
    }

    /// Its bytes now.
    pub(super) fn bytes(&self) -> Vec<u8> {
        let length = self.buffer.length() as usize;
        match self.buffer.contents() {
            // SAFETY: as in `new`; the work that named it has retired.
            Some(contents) => {
                unsafe { std::slice::from_raw_parts(contents.as_ptr(), length) }.to_vec()
            }
            None => Vec::new(),
        }
    }
}

/// The visible-function tables a run binds, each at its Metal buffer index ([`function_tables`]).
type BoundTables = [(u32, rt::VisibleFunctionTable)];

/// Encode `case`'s dispatch of `state` over `buffers`, `bound`'s textures and samplers and
/// `tables` in one command buffer, commit it and wait until it has retired, under the hang
/// protocol; a command buffer that did not complete fails the run.
fn dispatched(
    device: &rt::Device,
    device_type: DeviceType,
    state: &rt::ComputePipelineState,
    (buffers, members, bound, tables): (
        &BTreeMap<u32, Placed>,
        &BTreeMap<FieldKey, Placed>,
        &runtime_textures::Bound,
        &BoundTables,
    ),
    case: &ComputeCase,
    (dispatch, threads_per_group): (rt::Dispatch, [u32; 3]),
) -> Result<(), ExecutorError> {
    let fail = |what: &'static str| move |error: rt::Error| runtime_error(what, error);
    submitted(
        device,
        device_type,
        "a dispatch through the runtime",
        |command_buffer| {
            let mut encoder = command_buffer
                .compute_command_encoder(rt::DispatchType::Serial)
                .map_err(fail("the compute encoder"))?;
            encoder
                .set_compute_pipeline_state(state)
                .map_err(fail("the pipeline state"))?;
            for (&index, placed) in buffers {
                let buffer = Some(&placed.buffer);
                match case.bound_strides.get(&index) {
                    None => encoder.set_buffer(buffer, 0, index),
                    Some(&stride) => encoder.set_buffer_with_attribute_stride(
                        buffer,
                        0,
                        u64::from(stride),
                        index,
                    ),
                }
                .map_err(fail("a buffer"))?;
            }
            for (&index, texture) in &bound.textures {
                encoder
                    .set_texture(Some(texture), index)
                    .map_err(fail("a texture"))?;
            }
            for (&index, (sampler, clamps)) in &bound.samplers {
                match *clamps {
                    None => encoder.set_sampler_state(Some(sampler), index),
                    Some((min, max)) => {
                        encoder.set_sampler_state_with_lod_clamps(Some(sampler), min, max, index)
                    }
                }
                .map_err(fail("a sampler"))?;
            }
            for (index, table) in tables {
                encoder
                    .set_visible_function_table(Some(table), *index)
                    .map_err(fail("a visible-function table"))?;
            }
            let used = members
                .values()
                .map(|placed| rt::Resource::Buffer(&placed.buffer))
                .chain(bound.members.values().map(rt::Resource::Texture));
            for resource in used {
                encoder
                    .use_resource(resource, rt::ResourceUsage::READ | rt::ResourceUsage::WRITE)
                    .map_err(fail("an argument-buffer member's use"))?;
            }
            for (&index, &length) in &case.threadgroup_lengths {
                encoder
                    .set_threadgroup_memory_length(length, index)
                    .map_err(fail("a threadgroup memory length"))?;
            }
            if let Some([width, height]) = case.imageblock {
                encoder
                    .set_imageblock_size(width, height)
                    .map_err(fail("the imageblock size"))?;
            }
            if let Some(region) = case.stage_in_region {
                encoder.set_stage_in_region(rt::Region {
                    origin: region.origin,
                    size: region.size,
                });
            }
            match dispatch {
                rt::Dispatch::Threads(threads) => {
                    encoder.dispatch_threads(threads, threads_per_group)
                }
                rt::Dispatch::Threadgroups(groups) => {
                    encoder.dispatch_threadgroups(groups, threads_per_group)
                }
                rt::Dispatch::Indirect => {
                    return Err(ExecutorError::Failed(
                        "a run through the runtime dispatches by threads or threadgroups".into(),
                    ))
                }
            }
            .map_err(fail("the dispatch"))?;
            encoder.end_encoding();
            Ok(())
        },
    )
}

/// One command buffer of `device`'s, recorded by `record`, committed, and waited for until it has
/// retired under the hang protocol (`what` names the work); a command buffer that did not
/// complete fails the run.
pub(super) fn submitted(
    device: &rt::Device,
    device_type: DeviceType,
    what: &str,
    record: impl FnOnce(&rt::CommandBuffer) -> Result<(), ExecutorError>,
) -> Result<(), ExecutorError> {
    let fail = |what: &'static str| move |error: rt::Error| runtime_error(what, error);
    let queue = device.new_command_queue(1).map_err(fail("the queue"))?;
    let command_buffer = queue.command_buffer().map_err(fail("the command buffer"))?;
    let retired = Retired::watch(&command_buffer).map_err(fail("the completed handler"))?;
    record(&command_buffer)?;
    command_buffer.commit().map_err(fail("the commit"))?;
    wait_until_retired(
        &queue,
        &command_buffer,
        &retired,
        SubmissionBackend::vulkan(device_type),
        what,
    );
    match command_buffer.status() {
        rt::CommandBufferStatus::Completed => Ok(()),
        status => Err(ExecutorError::Failed(format!(
            "the command buffer ended {status:?}: {:?}",
            command_buffer.error()
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::{rt, runtime_error};
    use crate::check::admission::{ExecutorError, NotSupported};

    /// A pixel format the runtime makes no image of on the device, and an object or mesh
    /// threadgroup past the state's maximum on the device, are the device's refusal
    /// (`NotEnabled`); another gap of the runtime fails the row, as the case's structure classifies
    /// it as one the runtime runs.
    #[test]
    fn a_format_the_runtime_makes_no_image_of_is_the_devices_refusal() {
        let format = rt::Error::Unsupported(rt::Gap::TextureFormat {
            pixel_format: rt::PixelFormat::R8UnormSRGB,
            cause: rt::TextureFormatCause::FormatQuery,
        });
        assert!(matches!(
            runtime_error("texture 1", format),
            ExecutorError::NotSupported(NotSupported::NotEnabled(gaps))
                if gaps.len() == 1 && gaps[0].starts_with("texture 1: ")
        ));
        let bytes = rt::Error::Unsupported(rt::Gap::TextureBytes {
            pixel_format: rt::PixelFormat::Depth32FloatStencil8,
            cause: rt::TextureBytesCause::BothAspects,
        });
        assert!(matches!(
            runtime_error("texture 0 level 0", bytes),
            ExecutorError::Failed(_)
        ));
        let threads = rt::Error::Limit(rt::Limit::MeshThreadgroupThreads {
            stage: rt::Stage::Mesh,
            size: [256, 1, 1],
            max: 128,
            limit: rt::WorkGroupLimit::Invocations,
            device: 128,
        });
        assert!(matches!(
            runtime_error("the mesh draw", threads),
            ExecutorError::NotSupported(NotSupported::NotEnabled(gaps))
                if gaps.len() == 1 && gaps[0].starts_with("the mesh draw: ")
        ));
    }
}
