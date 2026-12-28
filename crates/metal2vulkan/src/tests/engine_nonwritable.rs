//! A `NonWritable` storage resource is one the module cannot write: the engine's guard over
//! its final modules.
//!
//! Vulkan reads the absence of the decoration as a demand: a graphics-stage module that declares
//! an undecorated storage buffer, storage image, or storage texel buffer requires its consumer to
//! enable `fragmentStoresAndAtomics` or `vertexPipelineStoresAndAtomics`, whether or not any store
//! exists (`VUID-RuntimeSpirv-NonWritable-06340`, `-06341`). The decoration is also an assertion
//! the driver may act on (read-only memory, a skipped barrier), and `spirv-val` does not check it
//! against the module's writes, so a wrong one is silent all the way to the device.
//!
//! This file supplies the check `spirv-val` does not: an independent walk of the final words that
//! roots every derived pointer and image at the variables it may come from, and fails when a store,
//! a copy, an atomic, or an image write may land on a decorated variable, or on another variable of
//! its descriptor binding (views of one binding are one memory). A written pointer or image the
//! walk cannot root counts as a write to every variable of its storage class. On a profile without
//! the two features it also requires the other direction, which the VUIDs make a validity rule
//! there: every storage resource of a compiled graphics module is decorated.
//!
//! A decorated resource's block or image type is no undecorated one's either: NVIDIA's compiler
//! (615.71.09) takes the decoration for the buffers of the type declared after it too, and a load of
//! a written one then reads the word from before the module's own store.
//!
//! The same walk also holds the access a compiled function reports for each slot to what its module
//! does. A consumer reads the reported access to decide what to stage, what to read back and which
//! barriers to place, so an access narrower than the module's is a missing barrier, or a write to
//! memory placed read-only. The interface takes it from what the body does (`memory::plan`), with
//! what loaded pointers may do to a slot whose address escapes, and from the stores emission merged
//! into their words; the sweep checks it against the final words: a buffer slot whose variables a
//! store, copy or atomic may write reports `write`, and one a load, copy or atomic may read reports
//! `read` (every atomic read-modify-write reads its word, a sub-word store's two included). It
//! checks the slots whose memory is a variable of their own: a kernel's buffers on a device that
//! binds them. A texture is an element of its class's set-1 array. Every other buffer is reached at
//! its device address, which a second walk follows from the push window ([`addresses`]), in every
//! stage: a slot whose address a store, copy or atomic goes through reports `write`. The other
//! direction is not checked: a reported access wider than the module's is legal.
//!
//! One sweep ([`check_part`]) compiles every entry point of every committed opaque-pointer fixture
//! once on each of its four profiles, and holds each module to the rules its profile is there for.

mod addresses;

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use crate::device::requirements::VkFeature;
use crate::device::{Device, DeviceDescription};
use crate::library::{CompiledFunction, FunctionStage, Library};
use crate::metal::format::storage_image_choice;
use crate::metal::PixelFormat;
use crate::pipeline::interface::StageInterface;
use crate::pipeline::sym::{ResourceKind, ResourceSlot};
use crate::pipeline::testing::{
    engine_dir, fixtures_dir, link_standalone, llvm_assemble_text, try_llvm_assemble, AssembleError,
};
use crate::pipeline::{
    AccessSet, ComputePipelineDescriptor, FunctionDescriptor, LoweringInputs, SlotClass,
    SlotInterface, SlotRef, Stage, StageSource,
};
use crate::Budget;

// ---- The independent walk ----

const OP_ENTRY_POINT: u32 = crate::spv::Op::EntryPoint as u32;
const OP_TYPE_IMAGE: u32 = crate::spv::Op::TypeImage as u32;
const OP_TYPE_SAMPLED_IMAGE: u32 = crate::spv::Op::TypeSampledImage as u32;
const OP_TYPE_ARRAY: u32 = crate::spv::Op::TypeArray as u32;
const OP_TYPE_RUNTIME_ARRAY: u32 = crate::spv::Op::TypeRuntimeArray as u32;
const OP_TYPE_POINTER: u32 = crate::spv::Op::TypePointer as u32;
const OP_FUNCTION: u32 = crate::spv::Op::Function as u32;
const OP_FUNCTION_PARAMETER: u32 = crate::spv::Op::FunctionParameter as u32;
const OP_UNDEF: u32 = crate::spv::Op::Undef as u32;
const OP_FUNCTION_CALL: u32 = crate::spv::Op::FunctionCall as u32;
const OP_VARIABLE: u32 = crate::spv::Op::Variable as u32;
const OP_IMAGE_TEXEL_POINTER: u32 = crate::spv::Op::ImageTexelPointer as u32;
const OP_LOAD: u32 = crate::spv::Op::Load as u32;
/// `OpAtomicLoad`: reads its pointer (operand 2).
const OP_ATOMIC_LOAD: u32 = crate::spv::Op::AtomicLoad as u32;
const OP_STORE: u32 = crate::spv::Op::Store as u32;
const OP_COPY_MEMORY: u32 = crate::spv::Op::CopyMemory as u32;
const OP_COPY_MEMORY_SIZED: u32 = crate::spv::Op::CopyMemorySized as u32;
const OP_ACCESS_CHAIN: u32 = crate::spv::Op::AccessChain as u32;
const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = crate::spv::Op::InBoundsAccessChain as u32;
const OP_PTR_ACCESS_CHAIN: u32 = crate::spv::Op::PtrAccessChain as u32;
const OP_IN_BOUNDS_PTR_ACCESS_CHAIN: u32 = crate::spv::Op::InBoundsPtrAccessChain as u32;
const OP_DECORATE: u32 = crate::spv::Op::Decorate as u32;
const OP_COPY_OBJECT: u32 = crate::spv::Op::CopyObject as u32;
const OP_SAMPLED_IMAGE: u32 = crate::spv::Op::SampledImage as u32;
const OP_IMAGE_WRITE: u32 = crate::spv::Op::ImageWrite as u32;
const OP_IMAGE: u32 = crate::spv::Op::Image as u32;
const OP_CONVERT_U_TO_PTR: u32 = crate::spv::Op::ConvertUToPtr as u32;
const OP_BITCAST: u32 = crate::spv::Op::Bitcast as u32;
const OP_SELECT: u32 = crate::spv::Op::Select as u32;
const OP_ATOMIC_STORE: u32 = crate::spv::Op::AtomicStore as u32;
const OP_PHI: u32 = crate::spv::Op::Phi as u32;
const OP_ATOMIC_FLAG_TEST_AND_SET: u32 = crate::spv::Op::AtomicFlagTestAndSet as u32;
const OP_ATOMIC_FLAG_CLEAR: u32 = crate::spv::Op::AtomicFlagClear as u32;
const OP_COPY_LOGICAL: u32 = crate::spv::Op::CopyLogical as u32;
/// `OpAtomicExchange` through `OpAtomicXor`: each reads and writes its pointer (operand 2).
const OP_ATOMIC_READ_MODIFY_WRITE: std::ops::RangeInclusive<u32> = 229..=242;
/// `OpAtomicFMinEXT`, `OpAtomicFMaxEXT`, `OpAtomicFAddEXT`: the same layout.
const OP_ATOMIC_FLOAT: [u32; 3] = [5614, 5615, 6035];

const DECORATION_BUFFER_BLOCK: u32 = 3;
const DECORATION_NON_WRITABLE: u32 = 24;
const DECORATION_BINDING: u32 = 33;
const DECORATION_DESCRIPTOR_SET: u32 = 34;

const STORAGE_CLASS_UNIFORM_CONSTANT: u32 = 0;
const STORAGE_CLASS_UNIFORM: u32 = 2;
const STORAGE_CLASS_STORAGE_BUFFER: u32 = 12;

/// `Vertex`, `TessellationControl`, `TessellationEvaluation`, `Geometry`, `Fragment`: the stages
/// the two VUIDs name.
const GRAPHICS_MODELS: std::ops::RangeInclusive<u32> = 0..=4;

/// The instructions of `words`: each opcode with its operand words.
fn instructions(words: &[u32]) -> Vec<(u32, &[u32])> {
    const HEADER_WORDS: usize = 5;
    let mut out = Vec::new();
    let mut index = HEADER_WORDS;
    while index < words.len() {
        let length = (words[index] >> 16) as usize;
        assert!(
            length > 0 && index + length <= words.len(),
            "the instruction at word {index} declares {length} words"
        );
        out.push((words[index] & 0xffff, &words[index + 1..index + length]));
        index += length;
    }
    out
}

/// What the walk learns of one module.
#[derive(Debug, Default)]
struct Walk {
    /// Whether an entry point is a graphics stage.
    graphics: bool,
    /// The storage buffers, storage images and storage texel buffers, by storage class.
    storage: BTreeMap<u32, u32>,
    /// The variables decorated `NonWritable`.
    decorated: BTreeSet<u32>,
    /// Each variable's `(set, binding)`.
    binding: BTreeMap<u32, (u32, u32)>,
    /// The type of each one's block or image.
    held: BTreeMap<u32, u32>,
    /// The variables a write may land on.
    written: BTreeSet<u32>,
    /// The buffer variables a load, an atomic or a copy's source may read.
    read: BTreeSet<u32>,
}

/// What an access does to the memory or image it reaches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Effect {
    /// A store, a copy's target, an atomic: `true` for an image write.
    Write { image: bool },
    /// A load, an atomic, a copy's source.
    Read,
}

/// Walk `words` (see the file docs). Panics on a written value whose origin the walk does not
/// model, rather than guessing.
fn walk(words: &[u32]) -> Walk {
    let instructions = instructions(words);
    let mut out = Walk::default();
    // Types: pointer (class, pointee), arrays' elements, images' `Sampled` operand.
    let mut pointer: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
    let mut element: BTreeMap<u32, u32> = BTreeMap::new();
    let mut image_sampled: BTreeMap<u32, u32> = BTreeMap::new();
    let mut sampled_image: BTreeSet<u32> = BTreeSet::new();
    let mut buffer_block: BTreeSet<u32> = BTreeSet::new();
    // Values: each result id's type and defining opcode, what it derives from, the parameters of
    // each function.
    let mut type_of: BTreeMap<u32, u32> = BTreeMap::new();
    let mut opcode_of: BTreeMap<u32, u32> = BTreeMap::new();
    let mut from: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut parameters: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut calls: Vec<(u32, Vec<u32>)> = Vec::new();
    let mut variables: BTreeMap<u32, u32> = BTreeMap::new();
    let mut targets: Vec<(u32, Effect)> = Vec::new();
    let mut function = None;
    for &(opcode, ops) in &instructions {
        match opcode {
            OP_ENTRY_POINT => out.graphics |= GRAPHICS_MODELS.contains(&ops[0]),
            OP_TYPE_POINTER => {
                pointer.insert(ops[0], (ops[1], ops[2]));
            }
            OP_TYPE_ARRAY | OP_TYPE_RUNTIME_ARRAY => {
                element.insert(ops[0], ops[1]);
            }
            OP_TYPE_IMAGE => {
                image_sampled.insert(ops[0], ops[6]);
            }
            OP_TYPE_SAMPLED_IMAGE => {
                sampled_image.insert(ops[0]);
            }
            OP_DECORATE => match ops[1] {
                DECORATION_NON_WRITABLE => {
                    out.decorated.insert(ops[0]);
                }
                DECORATION_BUFFER_BLOCK => {
                    buffer_block.insert(ops[0]);
                }
                DECORATION_DESCRIPTOR_SET => {
                    out.binding.entry(ops[0]).or_default().0 = ops[2];
                }
                DECORATION_BINDING => {
                    out.binding.entry(ops[0]).or_default().1 = ops[2];
                }
                _ => {}
            },
            OP_FUNCTION => function = Some(ops[1]),
            OP_FUNCTION_PARAMETER => {
                let f = function.expect("a parameter outside a function");
                parameters.entry(f).or_default().push(ops[1]);
            }
            OP_FUNCTION_CALL => calls.push((ops[2], ops[3..].to_vec())),
            OP_VARIABLE => {
                variables.insert(ops[1], ops[2]);
            }
            OP_STORE | OP_ATOMIC_STORE | OP_ATOMIC_FLAG_CLEAR => {
                targets.push((ops[0], Effect::Write { image: false }))
            }
            OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED => {
                targets.push((ops[0], Effect::Write { image: false }));
                targets.push((ops[1], Effect::Read));
            }
            OP_IMAGE_WRITE => targets.push((ops[0], Effect::Write { image: true })),
            OP_LOAD | OP_ATOMIC_LOAD => targets.push((ops[2], Effect::Read)),
            _ if OP_ATOMIC_READ_MODIFY_WRITE.contains(&opcode)
                || OP_ATOMIC_FLOAT.contains(&opcode)
                || opcode == OP_ATOMIC_FLAG_TEST_AND_SET =>
            {
                targets.push((ops[2], Effect::Write { image: false }));
                targets.push((ops[2], Effect::Read));
            }
            _ => {}
        }
        // The value instructions a pointer or an image passes through, each `[type, result, ..]`.
        let derives: Option<Vec<u32>> = match opcode {
            OP_ACCESS_CHAIN
            | OP_IN_BOUNDS_ACCESS_CHAIN
            | OP_PTR_ACCESS_CHAIN
            | OP_IN_BOUNDS_PTR_ACCESS_CHAIN
            | OP_COPY_OBJECT
            | OP_COPY_LOGICAL
            | OP_BITCAST
            | OP_IMAGE_TEXEL_POINTER
            | OP_SAMPLED_IMAGE
            | OP_IMAGE => Some(vec![ops[2]]),
            OP_SELECT => Some(vec![ops[3], ops[4]]),
            OP_PHI => Some(ops[2..].iter().step_by(2).copied().collect()),
            // Loading an image object from its variable. A loaded pointer is not followed: its
            // origin is whatever was stored, so a write through one is unrooted.
            OP_LOAD => Some(vec![ops[2]]),
            _ => None,
        };
        if let Some(sources) = derives {
            type_of.insert(ops[1], ops[0]);
            opcode_of.insert(ops[1], opcode);
            from.insert(ops[1], sources);
        } else if matches!(
            opcode,
            OP_VARIABLE | OP_FUNCTION_PARAMETER | OP_FUNCTION_CALL | OP_CONVERT_U_TO_PTR | OP_UNDEF
        ) {
            // Values with a type and no source the walk follows: a written one is unrooted.
            type_of.insert(ops[1], ops[0]);
            opcode_of.insert(ops[1], opcode);
        }
    }
    let is_image = |ty: u32| image_sampled.contains_key(&ty) || sampled_image.contains(&ty);
    // A load follows its pointer only when it loads an image object.
    from.retain(|id, _| {
        opcode_of.get(id) != Some(&OP_LOAD) || type_of.get(id).is_some_and(|t| is_image(*t))
    });
    for (callee, args) in calls {
        for (parameter, arg) in parameters.get(&callee).into_iter().flatten().zip(args) {
            from.entry(*parameter).or_default().push(arg);
        }
    }
    // The storage resources.
    let innermost = |mut ty: u32| {
        while let Some(&e) = element.get(&ty) {
            ty = e;
        }
        ty
    };
    for (&var, &class) in &variables {
        let Some(&(_, pointee)) = type_of.get(&var).and_then(|t| pointer.get(t)) else {
            continue;
        };
        let storage = match class {
            STORAGE_CLASS_STORAGE_BUFFER => true,
            STORAGE_CLASS_UNIFORM => buffer_block.contains(&innermost(pointee)),
            STORAGE_CLASS_UNIFORM_CONSTANT => image_sampled.get(&innermost(pointee)) == Some(&2),
            _ => false,
        };
        if storage {
            out.storage.insert(var, class);
            out.held.insert(var, innermost(pointee));
        }
    }
    // The buffer variables (storage and uniform), by storage class: what an unrooted load may
    // reach.
    let buffers: BTreeMap<u32, u32> = variables
        .iter()
        .filter(|&(_, &class)| {
            matches!(class, STORAGE_CLASS_STORAGE_BUFFER | STORAGE_CLASS_UNIFORM)
        })
        .map(|(&var, &class)| (var, class))
        .collect();
    // Root each access.
    for (target, effect) in targets {
        let mut roots = BTreeSet::new();
        let mut unrooted = Vec::new();
        let mut stack = vec![target];
        let mut seen = BTreeSet::new();
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            if variables.contains_key(&id) {
                roots.insert(id);
            } else if let Some(sources) = from.get(&id).filter(|s| !s.is_empty()) {
                stack.extend(sources);
            } else {
                unrooted.push(id);
            }
        }
        if effect == Effect::Read {
            (out.read).extend(roots.iter().filter(|var| buffers.contains_key(var)));
            for id in unrooted {
                // An unrooted load reaches every buffer of its pointer's storage class.
                if let Some(&(class, _)) = type_of.get(&id).and_then(|ty| pointer.get(ty)) {
                    out.read.extend(
                        buffers
                            .iter()
                            .filter(|&(_, &c)| c == class)
                            .map(|(&var, _)| var),
                    );
                }
            }
            continue;
        }
        let image_write = effect == (Effect::Write { image: true });
        out.written.extend(roots);
        for id in unrooted {
            // An unrooted written value writes every storage resource of its kind.
            let class = if image_write {
                Some(STORAGE_CLASS_UNIFORM_CONSTANT)
            } else {
                let ty = type_of.get(&id).unwrap_or_else(|| {
                    panic!(
                        "a write through %{id}, whose defining instruction the walk does not \
                         model:\n{}",
                        instructions
                            .iter()
                            .find(|(_, ops)| ops.get(1) == Some(&id))
                            .map_or("not found".to_owned(), |(op, ops)| format!("{op} {ops:?}"))
                    )
                });
                pointer.get(ty).map(|&(class, _)| class)
            };
            if let Some(class) = class {
                out.written.extend(
                    out.storage
                        .iter()
                        .filter(|&(_, &c)| c == class)
                        .map(|(&var, _)| var),
                );
            }
        }
    }
    out
}

/// What [`check`] counted in one module.
#[derive(Debug, Default)]
struct Counts {
    graphics: usize,
    decorated: usize,
    written_storage: usize,
    /// Graphics modules with a storage resource, compiled for a profile without the stores.
    without_stores: usize,
}

/// The two rules over one module's words (see the file docs). `stores` says whether the profile
/// enables the graphics stages' stores and atomics.
fn check(label: &str, words: &[u32], stores: bool) -> Counts {
    let w = walk(words);
    // Every variable of a written variable's binding is written.
    let written_bindings: BTreeSet<(u32, u32)> = w
        .written
        .iter()
        .filter_map(|var| w.binding.get(var).copied())
        .collect();
    for &var in &w.decorated {
        let shares = w
            .binding
            .get(&var)
            .is_some_and(|b| written_bindings.contains(b));
        assert!(
            !w.written.contains(&var) && !shares,
            "{label}: %{var} is decorated NonWritable, but a write may land on it or on another \
             variable of its binding {:?}",
            w.binding.get(&var)
        );
    }
    let read_only: BTreeSet<u32> = (w.held.iter())
        .filter(|(var, _)| w.decorated.contains(var))
        .map(|(_, ty)| *ty)
        .collect();
    for (var, ty) in &w.held {
        assert!(
            w.decorated.contains(var) || !read_only.contains(ty),
            "{label}: the storage resource %{var} (binding {:?}) is not decorated NonWritable, and \
             its block or image type %{ty} is that of one that is",
            w.binding.get(var)
        );
    }
    if w.graphics && !stores {
        for &var in w.storage.keys() {
            assert!(
                w.decorated.contains(&var),
                "{label}: a graphics module compiled for a profile without the graphics stages' \
                 stores and atomics declares the storage resource %{var} (binding {:?}) without \
                 NonWritable, which VUID-RuntimeSpirv-NonWritable-06340/06341 forbid",
                w.binding.get(&var)
            );
        }
    }
    Counts {
        graphics: usize::from(w.graphics),
        decorated: w.decorated.len(),
        written_storage: w
            .written
            .intersection(&w.storage.keys().copied().collect())
            .count(),
        without_stores: usize::from(w.graphics && !stores && !w.storage.is_empty()),
    }
}

// ---- Compiling ----

/// The device the authored kernels and the access sweep bind a kernel's buffers on: the 780M's,
/// whose limits and robustness take the bound form (`DeviceProfile::binds_kernel_buffers`), and
/// whose slots hold both narrow units.
const BINDS: &str = "amd-780m-hawkpoint-radv";

/// [`BINDS`] without the graphics stages' stores and atomics, 8- and 16-bit storage access and
/// `shaderInt16`: a device that binds a kernel's buffers, has neither stores feature, and holds no
/// narrow unit in a slot's views.
const BARE: &str = "amd-780m-hawkpoint-radv without stores and narrow access";

/// The profiles every input compiles on, and whether each enables `fragmentStoresAndAtomics` and
/// `vertexPipelineStoresAndAtomics`: two devices that have both, and one that has neither.
const PROFILES: [(&str, bool); 3] = [
    ("nvidia-rtx5080-laptop", true),
    (BINDS, true),
    (BARE, false),
];

/// Committed profile `stem`'s description, or [`BARE`]'s ([`BINDS`]'s without its features).
fn description(stem: &str) -> DeviceDescription {
    let file = if stem == BARE { BINDS } else { stem };
    let mut desc = crate::pipeline::testing::description(file).expect("description");
    if stem == BARE {
        for f in [
            VkFeature::FragmentStoresAndAtomics,
            VkFeature::VertexPipelineStoresAndAtomics,
            VkFeature::StorageBuffer8BitAccess,
            VkFeature::StorageBuffer16BitAccess,
            VkFeature::UniformAndStorageBuffer8BitAccess,
            VkFeature::UniformAndStorageBuffer16BitAccess,
            VkFeature::ShaderInt16,
        ] {
            desc.features.remove(&f);
        }
    }
    desc
}

/// The device of [`description`].
fn device(stem: &str) -> Device {
    Device::from_queries(description(stem)).unwrap_or_else(|e| panic!("{stem}: {e}"))
}

/// The name [`bare_with_16_bit`]'s device goes by in the access sweep.
const BARE_WITH_16_BIT: &str = "amd-780m-hawkpoint-radv without stores and 8-bit access";

/// [`BARE`] with `shaderInt16` and `storageBuffer16BitAccess`: a slot's views hold the 16-bit unit
/// and not the 8-bit one.
fn bare_with_16_bit() -> Device {
    let mut desc = description(BARE);
    desc.features
        .extend([VkFeature::ShaderInt16, VkFeature::StorageBuffer16BitAccess]);
    Device::from_queries(desc).unwrap_or_else(|e| panic!("{BARE_WITH_16_BIT}: {e}"))
}

/// Each entry point of `library` that compiles on `device`, by name and stage. Refusals are skipped:
/// the suites that own those inputs report on them.
fn compiled(library: &Library, device: &Device) -> Vec<(String, FunctionStage, CompiledFunction)> {
    (0u32..)
        .zip(library.functions())
        .filter(|(_, info)| info.stage != FunctionStage::Visible)
        .filter_map(|(index, info)| {
            let function = FunctionDescriptor::new(library.function_at(index).ok()?);
            let compiled =
                device.compile_function(&function, &LoweringInputs::new(), &Budget::default());
            Some((info.name.to_owned(), info.stage, compiled.ok()?))
        })
        .collect()
}

/// The final words of `compiled` as a compute pipeline makes them of a kernel, or `None` where the
/// pipeline is refused.
fn kernel_words(compiled: CompiledFunction, device: &Device) -> Option<Vec<u32>> {
    let descriptor = ComputePipelineDescriptor::new(StageSource::Compiled(compiled));
    let pipeline = device.compile_compute_pipeline(&descriptor, &Budget::default());
    Some(pipeline.ok()?.stage.spirv.to_vec())
}

// ---- Authored inputs ----

/// The `(set, binding)` link gave each resource of a stage linked alone.
type Bindings = BTreeMap<ResourceSlot, (u32, u32)>;

/// The module header and trailer of the authored inputs: Metal 4's target and the AIR version
/// metadata a compiled `.air` carries.
fn authored(body: &str) -> String {
    format!(
        r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

{body}
!air.version = !{{!93}}
!air.language_version = !{{!94}}
!93 = !{{i32 2, i32 8, i32 0}}
!94 = !{{!"Metal", i32 4, i32 0, i32 0}}
"#
    )
}

/// A fragment function that only reads its buffer and its `read_write` texture: on a device
/// without `fragmentStoresAndAtomics` it must compile, with every storage resource it declares
/// decorated.
const READ_ONLY: &str = r#"define <4 x float> @read_only(<4 x float> noundef %position, ptr addrspace(1) noundef %buffer, ptr addrspace(1) %texture) local_unnamed_addr #0 {
  %s = tail call ptr addrspace(2) @air.get_read_sampler() #1
  %t = tail call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) readonly captures(none) %texture, ptr addrspace(2) %s, <2 x i32> zeroinitializer, <2 x i32> zeroinitializer, i32 0, i32 3) #2
  %tv = extractvalue { <4 x float>, i8 } %t, 0
  %b = load float, ptr addrspace(1) %buffer, align 4
  %bv = insertelement <4 x float> %tv, float %b, i64 0
  ret <4 x float> %bv
}

declare ptr addrspace(2) @air.get_read_sampler() local_unnamed_addr #1
declare { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) readonly captures(none), ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32) local_unnamed_addr #2

attributes #0 = { nounwind }
attributes #1 = { nounwind willreturn memory(inaccessiblemem: read) }
attributes #2 = { nounwind willreturn memory(argmem: read) }

!air.fragment = !{!0}
!0 = !{ptr @read_only, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!3 = !{!4, !5, !6}
!4 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!5 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"buffer"}
!6 = !{i32 2, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.arg_type_name", !"texture2d<float, read_write>", !"air.arg_name", !"texture"}
"#;

/// The one entry point of `body` compiled on profile `stem`, checked by both rules, with the `(set,
/// binding)` of each of its resources. Each fragment texture slot in `storage` is a storage texture
/// of `R32Float`, under the choice `storage_image_choice` makes on the profile.
fn authored_module(label: &str, body: &str, stem: &str, storage: &[u32]) -> (Vec<u32>, Bindings) {
    let bitcode = llvm_assemble_text(&authored(body));
    let library = Library::from_air(&bitcode).unwrap_or_else(|e| panic!("{label}: {e}"));
    let device = device(stem);
    let function = FunctionDescriptor::new(library.function_at(0).expect("the entry point"));
    let mut inputs = LoweringInputs::new();
    for &index in storage {
        let choice = storage_image_choice(PixelFormat::R32Float, device.profile())
            .unwrap_or_else(|e| panic!("{label} on {stem}: R32Float storage: {e}"));
        let slot = SlotRef {
            stage: Stage::Fragment,
            class: SlotClass::Texture,
            index,
        };
        inputs.storage_images.insert(slot, choice);
    }
    let compiled = device
        .compile_function(&function, &inputs, &Budget::default())
        .unwrap_or_else(|e| panic!("{label} on {stem}: {e}"));
    let (table, words) = link_standalone(compiled.artifact(), device.profile())
        .unwrap_or_else(|e| panic!("{label} on {stem}: link: {e}"));
    let stores = PROFILES
        .iter()
        .find(|(s, _)| *s == stem)
        .map(|&(_, stores)| stores)
        .expect("a listed profile");
    check(label, &words, stores);
    (words, table.bindings)
}

/// The walk is not vacuous: decorating by hand the buffer the merged-stores kernel writes whole
/// words to (`words`, bound on [`BINDS`]) is caught.
#[test]
fn the_walk_catches_a_decoration_on_a_written_buffer() {
    let (words, bindings) = authored_module("the merged-stores kernel", MERGED_STORES, BINDS, &[]);
    let slot = ResourceSlot {
        stage: Stage::Kernel,
        kind: ResourceKind::Buffer,
        index: 2,
    };
    let written = *bindings
        .get(&slot)
        .expect("the kernel's `words` buffer is bound");
    let w = walk(&words);
    let var = *w
        .binding
        .iter()
        .find(|&(_, &b)| b == written)
        .map(|(var, _)| var)
        .expect("the written buffer's variable");
    // `OpDecorate %var NonWritable`, placed before the module's first decoration.
    let first = instructions(&words)
        .iter()
        .scan(5usize, |at, &(opcode, ops)| {
            let here = *at;
            *at += ops.len() + 1;
            Some((here, opcode))
        })
        .find(|&(_, opcode)| opcode == OP_DECORATE)
        .map(|(at, _)| at)
        .expect("a decoration");
    let mut forged = words[..first].to_vec();
    forged.extend([(3 << 16) | OP_DECORATE, var, DECORATION_NON_WRITABLE]);
    forged.extend_from_slice(&words[first..]);
    let caught = std::panic::catch_unwind(|| check("the forged module", &forged, true));
    assert!(
        caught.is_err(),
        "the walk accepted NonWritable on the buffer the module stores through"
    );
}

/// A fragment function that only reads compiles on a device without the stores features, and
/// keeps both rules there (`authored_module` checks them).
#[test]
fn a_fragment_function_that_only_reads_compiles_without_the_stores_feature() {
    let _ = authored_module("the read-only fragment function", READ_ONLY, BARE, &[0]);
}

// ---- The reported access ----

/// What [`check_access`] counted in one module.
#[derive(Debug, Default)]
struct AccessCounts {
    buffers: usize,
    written: usize,
    read: usize,
    /// One line per slot whose reported access is narrower than its module's.
    narrower: Vec<String>,
}

/// What [`check_addresses`] counted, and the slots that report less than their module does.
#[derive(Debug, Default)]
struct AddressCounts {
    pushed: usize,
    written: usize,
    wrong: Vec<String>,
}

/// Every buffer slot `bindings` binds in a module, against what the module does through that
/// binding (see the file docs). A texture is an element of its class's set-1 array, which the
/// stage's other textures of that class share, so no texture slot has memory of its own here.
fn check_access(
    label: &str,
    words: &[u32],
    bindings: &Bindings,
    slots: &BTreeMap<SlotRef, SlotInterface>,
) -> AccessCounts {
    let w = walk(words);
    let mut counts = AccessCounts::default();
    for (resource, &bound) in bindings {
        if resource.kind != ResourceKind::Buffer {
            continue;
        }
        let slot = SlotRef {
            stage: resource.stage,
            class: SlotClass::Buffer,
            index: resource.index,
        };
        let Some(SlotInterface::Buffer(b)) = slots.get(&slot) else {
            panic!("{label}: {resource:?} is bound but {slot:?} is not a buffer slot");
        };
        let vars: BTreeSet<u32> = w
            .binding
            .iter()
            .filter(|&(_, &b)| b == bound)
            .map(|(&var, _)| var)
            .collect();
        let (written, read) = (!w.written.is_disjoint(&vars), !w.read.is_disjoint(&vars));
        counts.buffers += 1;
        if (written && !b.access.write) || (read && !b.access.read) {
            counts.narrower.push(format!(
                "{label}: {slot:?} reports {b:?}, but its module may write it: {written}, read                  it: {read} (binding {bound:?})"
            ));
        }
        counts.written += usize::from(written);
        counts.read += usize::from(read);
    }
    counts
}

/// Every buffer slot the module `words` of `interface` reaches at its pushed address, against what
/// the module does through that address ([`addresses`]).
fn check_addresses(label: &str, words: &[u32], interface: &StageInterface) -> AddressCounts {
    let reached = addresses::reached(words, &interface.push);
    let mut counts = AddressCounts {
        pushed: reached.pushed.len(),
        written: reached.written.len(),
        wrong: Vec::new(),
    };
    for index in reached.written {
        let slot = SlotRef {
            stage: interface.stage,
            class: SlotClass::Buffer,
            index,
        };
        let Some(SlotInterface::Buffer(b)) = interface.slots.get(&slot) else {
            panic!("{label}: {slot:?} has an address and is not a buffer slot");
        };
        if !b.access.write {
            (counts.wrong).push(format!(
                "{label}: {slot:?} reports {b:?}, and its module may write through its address"
            ));
        }
    }
    counts
}

/// A kernel whose four buffers AIR declares `air.write` (the most storage buffers the runtime's
/// floor gives a stage): a byte at `gid` of `bytes`, a `ushort` at `gid` of `halves`, a `uint` at `gid`
/// of `words`, and a byte at `gid` through a pointer that selects `bytes` or `other` by the
/// thread's parity (a store with two candidate slots, dispatched by root, `other`'s only store).
/// A byte or `ushort` store merges into its word through the sub-word store's two atomics, which
/// read the word, unless the slot's narrow views hold its unit; the `uint` store never does.
const MERGED_STORES: &str = r#"define void @merged_stores(ptr addrspace(1) noundef %bytes, ptr addrspace(1) noundef %halves, ptr addrspace(1) noundef %words, ptr addrspace(1) noundef %other, i32 noundef %gid) local_unnamed_addr #0 {
  %i = zext i32 %gid to i64
  %b = trunc i32 %gid to i8
  %pb = getelementptr inbounds i8, ptr addrspace(1) %bytes, i64 %i
  store i8 %b, ptr addrspace(1) %pb, align 1
  %h = trunc i32 %gid to i16
  %ph = getelementptr inbounds i16, ptr addrspace(1) %halves, i64 %i
  store i16 %h, ptr addrspace(1) %ph, align 2
  %pw = getelementptr inbounds i32, ptr addrspace(1) %words, i64 %i
  store i32 %gid, ptr addrspace(1) %pw, align 4
  %odd = trunc i32 %gid to i1
  %side = select i1 %odd, ptr addrspace(1) %bytes, ptr addrspace(1) %other
  %ps = getelementptr inbounds i8, ptr addrspace(1) %side, i64 %i
  store i8 %b, ptr addrspace(1) %ps, align 1
  ret void
}

attributes #0 = { nounwind }

!air.kernel = !{!0}
!0 = !{ptr @merged_stores, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6, !7}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"bytes"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"ushort", !"air.arg_name", !"halves"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"words"}
!6 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"other"}
!7 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
"#;

/// `NonReadable` (SPIR-V `Decoration` 25).
const DECORATION_NON_READABLE: u32 = 25;

/// The variables of `words` decorated `decoration`.
fn decorated_with(words: &[u32], decoration: u32) -> BTreeSet<u32> {
    instructions(words)
        .into_iter()
        .filter(|&(opcode, ops)| opcode == OP_DECORATE && ops.get(1) == Some(&decoration))
        .map(|(_, ops)| ops[0])
        .collect()
}

/// A store merged into its word reads the word, so its slot reports a read, and nothing declares
/// the slot's variable unreadable. On [`BARE`], with no narrow storage access, every byte and
/// `ushort` store merges: their slots, `other` through the root dispatch, report `read` and
/// `write`, and the module's atomics read each of them. On [`BINDS`], whose slots hold both
/// narrow units, each such store is one plain unit store and every slot reports `write` alone, as
/// the `uint` slot does on both.
#[test]
fn a_store_merged_into_its_word_reports_a_read_of_its_slot() {
    let bitcode = llvm_assemble_text(&authored(MERGED_STORES));
    let library = Library::from_air(&bitcode).expect("the kernel decodes");
    // (Metal index, name, whether its store is narrower than a word)
    let buffers = [
        (0, "bytes", true),
        (1, "halves", true),
        (2, "words", false),
        (3, "other", true),
    ];
    for (stem, narrow_units) in [(BARE, false), (BINDS, true)] {
        let device = device(stem);
        let function = FunctionDescriptor::new(library.function_at(0).expect("the kernel"));
        let compiled = device
            .compile_function(&function, &LoweringInputs::new(), &Budget::default())
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        let (table, words) = link_standalone(compiled.artifact(), device.profile())
            .unwrap_or_else(|e| panic!("{stem}: link: {e}"));
        let slots = &compiled.artifact().interface.slots;
        let w = walk(&words);
        let unreadable = decorated_with(&words, DECORATION_NON_READABLE);
        for (index, name, narrow) in buffers {
            let merged = narrow && !narrow_units;
            let slot = SlotRef {
                stage: Stage::Kernel,
                class: SlotClass::Buffer,
                index,
            };
            let Some(SlotInterface::Buffer(buffer)) = slots.get(&slot) else {
                panic!("{stem}: {name} is not a buffer slot: {slots:?}");
            };
            let expected = if merged {
                AccessSet::READ_WRITE
            } else {
                AccessSet::WRITE
            };
            assert_eq!(buffer.access, expected, "{stem}: {name}'s reported access");
            let resource = ResourceSlot {
                stage: Stage::Kernel,
                kind: ResourceKind::Buffer,
                index,
            };
            let bound = *table
                .bindings
                .get(&resource)
                .unwrap_or_else(|| panic!("{stem}: {name} is not bound"));
            let vars: BTreeSet<u32> = w
                .binding
                .iter()
                .filter(|&(_, &b)| b == bound)
                .map(|(&var, _)| var)
                .collect();
            assert!(!vars.is_empty(), "{stem}: {name} has no variable");
            // The kernel loads nothing, so only a merged store's atomics read a slot.
            assert_eq!(
                !w.read.is_disjoint(&vars),
                merged,
                "{stem}: whether the module reads {name}"
            );
            assert!(
                !w.written.is_disjoint(&vars),
                "{stem}: the module writes {name}"
            );
            assert!(
                unreadable.is_disjoint(&vars),
                "{stem}: {name}'s variable is decorated NonReadable"
            );
        }
        let counts = check_access("merged stores", &words, &table.bindings, slots);
        assert!(counts.narrower.is_empty(), "{:?}", counts.narrower);
    }
}

/// Two kernels whose slot `out` escapes (each thread stores its element's address into
/// `table`) and is then reached only through a pointer loaded back from a neighbour's entry: the
/// first stores through it, the second loads through it into `quiet`. `quiet` never escapes.
const ESCAPED_SLOTS: &str = r#"define void @escaped_written(ptr addrspace(1) noundef %out, ptr addrspace(1) noundef %table, ptr addrspace(1) noundef %quiet, i32 noundef %gid) local_unnamed_addr #0 {
  %i = zext i32 %gid to i64
  %entry = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %table, i64 %i
  %mine = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %i
  store ptr addrspace(1) %mine, ptr addrspace(1) %entry, align 8
  %j = xor i64 %i, 1
  %theirs = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %table, i64 %j
  %p = load ptr addrspace(1), ptr addrspace(1) %theirs, align 8
  store i32 %gid, ptr addrspace(1) %p, align 4
  %q = getelementptr inbounds i32, ptr addrspace(1) %quiet, i64 %i
  store i32 %gid, ptr addrspace(1) %q, align 4
  ret void
}

define void @escaped_read(ptr addrspace(1) noundef %out, ptr addrspace(1) noundef %table, ptr addrspace(1) noundef %quiet, i32 noundef %gid) local_unnamed_addr #0 {
  %i = zext i32 %gid to i64
  %entry = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %table, i64 %i
  %mine = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %i
  store ptr addrspace(1) %mine, ptr addrspace(1) %entry, align 8
  %j = xor i64 %i, 1
  %theirs = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %table, i64 %j
  %p = load ptr addrspace(1), ptr addrspace(1) %theirs, align 8
  %v = load i32, ptr addrspace(1) %p, align 4
  %q = getelementptr inbounds i32, ptr addrspace(1) %quiet, i64 %i
  store i32 %v, ptr addrspace(1) %q, align 4
  ret void
}

attributes #0 = { nounwind }

!air.kernel = !{!0, !10}
!0 = !{ptr @escaped_written, !1, !2}
!10 = !{ptr @escaped_read, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"uint*", !"air.arg_name", !"table"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"quiet"}
!6 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
"#;

/// A slot whose address escapes is in the reach of every access through a loaded pointer: on a
/// profile with device addresses, `out`, which the function reaches only through a pointer it loads
/// back, reports a write where some such access stores (and a read: a store through a device
/// address may merge its words) and a read where one only loads. Before, it reported neither, and a
/// consumer placed no barrier for it. `quiet`, which does not escape, reports its own accesses
/// alone, and `table` its pointer stores and loads. The accesses the module makes through the
/// loaded pointer are device-address accesses, which no descriptor binding of the walk sees, so the
/// walk's coverage check does not reach them.
#[test]
fn an_escaped_slot_reports_what_loaded_pointers_may_do_to_it() {
    let bitcode = llvm_assemble_text(&authored(ESCAPED_SLOTS));
    let library = Library::from_air(&bitcode).expect("the kernels decode");
    let slot = |index| SlotRef {
        stage: Stage::Kernel,
        class: SlotClass::Buffer,
        index,
    };
    // (function index, name, out's expected access, quiet's)
    let kernels = [
        (
            0,
            "escaped_written",
            AccessSet::READ_WRITE,
            AccessSet::WRITE,
        ),
        (1, "escaped_read", AccessSet::READ, AccessSet::WRITE),
    ];
    for stem in ["moltenvk-m3", "nvidia-rtx5080-laptop"] {
        let device = device(stem);
        for (index, name, out, quiet) in kernels {
            let function = FunctionDescriptor::new(library.function_at(index).expect(name));
            let compiled = device
                .compile_function(&function, &LoweringInputs::new(), &Budget::default())
                .unwrap_or_else(|e| panic!("{stem}: {name}: {e}"));
            let slots = &compiled.artifact().interface.slots;
            for (index, slot_name, expected) in [
                (0, "out", out),
                (1, "table", AccessSet::READ_WRITE),
                (2, "quiet", quiet),
            ] {
                let Some(SlotInterface::Buffer(buffer)) = slots.get(&slot(index)) else {
                    panic!("{stem}: {name}: {slot_name} is not a buffer slot: {slots:?}");
                };
                assert_eq!(
                    buffer.access, expected,
                    "{stem}: {name}: {slot_name}'s reported access"
                );
            }
        }
    }
}

// ---- The fixture sweep ----

/// The committed opaque-pointer fixtures: the `.ll` files of `validation/fixtures/public` and its
/// `engine/` directory, without the typed-pointer `.air.ll` ones (`xcrun metal-as`).
fn fixtures() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    for dir in [fixtures_dir(), engine_dir()] {
        for entry in std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
            let path = entry.expect("fixture directory entry").path();
            let name = path.file_name().map(|n| n.to_string_lossy().into_owned());
            if name.is_some_and(|n| n.ends_with(".ll") && !n.ends_with(".air.ll")) {
                paths.push(path);
            }
        }
    }
    paths.sort();
    paths
}

/// One profile of the sweep, and the rules its modules are held to.
struct Swept {
    stem: &'static str,
    device: Device,
    /// The decoration's rules ([`check`]), with whether the profile enables the graphics stages'
    /// stores and atomics.
    decoration: Option<bool>,
    /// The reported access ([`check_access`]).
    access: bool,
}

/// The sweep's profiles: [`PROFILES`] for the decoration's rules, and for the reported access those
/// that bind a kernel's buffers by descriptor, so each such slot's memory is a variable of the
/// module. These differ in which narrow units a slot's views hold, and so in which stores merge
/// into their words: [`BARE`] has no 8- or 16-bit storage access, [`BARE_WITH_16_BIT`] no 8-bit
/// access, and [`BINDS`] both widths.
fn swept() -> Vec<Swept> {
    let decorated = PROFILES.iter().map(|&(stem, stores)| Swept {
        stem,
        device: device(stem),
        decoration: Some(stores),
        access: [BARE, BINDS].contains(&stem),
    });
    let reported = Swept {
        stem: BARE_WITH_16_BIT,
        device: bare_with_16_bit(),
        decoration: None,
        access: true,
    };
    decorated.chain([reported]).collect()
}

/// Part `part` of `of`: every entry point of every fixture whose position is `part` modulo `of`,
/// compiled once on each of [`swept`]'s profiles. Its module keeps the decoration's rules (a
/// kernel's as a compute pipeline links it, any other stage's linked alone), and the access it
/// reports covers what its module, linked alone, does.
fn check_part(part: usize, of: usize) {
    let profiles = swept();
    let (mut total, mut reported) = (Counts::default(), AccessCounts::default());
    let mut addressed = AddressCounts::default();
    let (mut decorated_modules, mut reported_modules) = (0usize, 0usize);
    for path in fixtures().into_iter().skip(part).step_by(of) {
        let label = path
            .strip_prefix(fixtures_dir())
            .unwrap_or(&path)
            .display()
            .to_string();
        let bitcode = match try_llvm_assemble(&path).map_err(AssembleError::rejection) {
            Ok(bitcode) => bitcode,
            Err(why) => {
                eprintln!("{label}: this llvm-as rejects it, so it is not checked: {why}");
                continue;
            }
        };
        let Ok(library) = Library::from_air(&bitcode) else {
            continue;
        };
        for on in &profiles {
            for (entry, stage, compiled) in compiled(&library, &on.device) {
                let label = format!("{label} {entry} on {}", on.stem);
                let alone = link_standalone(compiled.artifact(), on.device.profile()).ok();
                if let (true, Some((table, words))) = (on.access, &alone) {
                    let slots = &compiled.artifact().interface.slots;
                    let counts = check_access(&label, words, &table.bindings, slots);
                    reported_modules += 1;
                    reported.buffers += counts.buffers;
                    reported.written += counts.written;
                    reported.read += counts.read;
                    reported.narrower.extend(counts.narrower);
                }
                if let Some((_, words)) = &alone {
                    let counts = check_addresses(&label, words, &compiled.artifact().interface);
                    addressed.pushed += counts.pushed;
                    addressed.written += counts.written;
                    addressed.wrong.extend(counts.wrong);
                }
                let Some(stores) = on.decoration else {
                    continue;
                };
                let words = if stage == FunctionStage::Kernel {
                    kernel_words(compiled, &on.device)
                } else {
                    alone.map(|(_, words)| words)
                };
                if let Some(words) = words {
                    let counts = check(&label, &words, stores);
                    decorated_modules += 1;
                    total.graphics += counts.graphics;
                    total.decorated += counts.decorated;
                    total.written_storage += counts.written_storage;
                    total.without_stores += counts.without_stores;
                }
            }
        }
    }
    eprintln!(
        "part {} of {of}: {decorated_modules} modules checked for the decoration: {} graphics, {} \
         NonWritable variables, {} written storage resources; {} graphics modules with a storage \
         resource on a profile without the stores. {reported_modules} modules checked for the \
         reported access: {} buffer slots; {} written, {} read. {} slots reached at their \
         addresses: {} written through them",
        part + 1,
        total.graphics,
        total.decorated,
        total.written_storage,
        total.without_stores,
        reported.buffers,
        reported.written,
        reported.read,
        addressed.pushed,
        addressed.written
    );
    assert!(
        addressed.wrong.is_empty(),
        "{} slots report no write, though their module may write through their address:\n{}",
        addressed.wrong.len(),
        addressed.wrong.join("\n")
    );
    assert!(
        reported.narrower.is_empty(),
        "{} slots report an access narrower than their module's:\n{}",
        reported.narrower.len(),
        reported.narrower.join("\n")
    );
    // The floors leave room for fixtures to come and go.
    assert!(
        decorated_modules >= 1000 / of
            && total.graphics >= 200 / of
            && total.decorated >= 30 / of
            && reported_modules >= 1000 / of
            && reported.buffers >= 1000 / of
            && addressed.pushed >= 1000 / of
            && addressed.written >= 200 / of,
        "the sweep checked far fewer modules than expected: {decorated_modules} modules, {} \
         graphics, {} decorated variables; {reported_modules} modules, {} buffer slots; {} slots \
         reached at their addresses, {} written",
        total.graphics,
        total.decorated,
        reported.buffers,
        addressed.pushed,
        addressed.written
    );
}

#[test]
fn every_public_fixture_keeps_both_rules_part_1_of_2() {
    check_part(0, 2);
}

#[test]
fn every_public_fixture_keeps_both_rules_part_2_of_2() {
    check_part(1, 2);
}
