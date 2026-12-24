//! Shared SPIR-V test helpers: for the crate's tests, `spirv_val` for an explicit target
//! environment and the profile-driven `assert_valid` every test that produces SPIR-V goes through,
//! on the plan the profile gives (`DeviceProfile::spirv_validation`: its target environments and
//! the layout relaxations it enables).
//!
//! The product runs no external tool: the `spirv-val` and `spirv-dis` runs are the dev-tools
//! crate's (`metal2vulkan_devtools::spirv`), so the helpers that run them are the crate's tests'
//! alone, and validation runs its L3 through the same crate on the same public plan. They are test
//! and validation helpers, never on a product path.

pub mod barriers;
pub mod forwarding;

use std::collections::BTreeMap;
use std::sync::OnceLock;

#[cfg(test)]
pub use metal2vulkan_devtools::spirv::{spirv_dis, L3Failure};

#[cfg(test)]
use crate::budget::{Budget, Meter};
use crate::device::profile::DeviceProfile;
use crate::device::requirements::{ApiVersion, Requirements, VkFeature};
use crate::device::{Device, DeviceDescription};
use crate::pipeline::sym::Symbol;
#[cfg(test)]
use crate::spirv::ir::TypedModule;
use crate::spirv::serialize::RelocatableModule;
#[cfg(test)]
use crate::spirv::serialize::{relocate, serialize};

/// A `spirv-val --target-env` value. Every profile emits SPIR-V 1.5, which both accept.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TargetEnv {
    Vulkan1_2,
    Vulkan1_3,
    Vulkan1_4,
}

impl TargetEnv {
    /// The `--target-env` argument.
    pub fn arg(self) -> &'static str {
        match self {
            TargetEnv::Vulkan1_2 => "vulkan1.2",
            TargetEnv::Vulkan1_3 => "vulkan1.3",
            TargetEnv::Vulkan1_4 => "vulkan1.4",
        }
    }

    /// The environment of a device's API version (the floor is 1.2; versions above the newest
    /// environment `spirv-val` knows use the newest).
    pub fn for_api(v: ApiVersion) -> TargetEnv {
        if v >= (ApiVersion { major: 1, minor: 4 }) {
            TargetEnv::Vulkan1_4
        } else if v >= ApiVersion::V1_3 {
            TargetEnv::Vulkan1_3
        } else {
            TargetEnv::Vulkan1_2
        }
    }

    /// The environments L3 validates a module for `profile` under: Vulkan 1.2 and the profile's own
    /// API environment.
    pub fn for_profile(profile: &DeviceProfile) -> Vec<TargetEnv> {
        let own = TargetEnv::for_api(profile.fields().api_version);
        if own == TargetEnv::Vulkan1_2 {
            vec![own]
        } else {
            vec![TargetEnv::Vulkan1_2, own]
        }
    }
}

/// `spirv-val` options that relax a check because a device feature is enabled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ValOptions {
    /// `--scalar-block-layout` (`scalarBlockLayout`).
    pub scalar_block_layout: bool,
    /// `--uniform-buffer-standard-layout` (`uniformBufferStandardLayout`).
    pub uniform_buffer_standard_layout: bool,
    /// `--allow-localsizeid` (`maintenance4`, needed for `LocalSizeId` under Vulkan 1.2).
    pub allow_localsizeid: bool,
    /// `--allow-offset-texture-operand` (`maintenance8`, needed for `Offset` outside a gather,
    /// VUID-RuntimeSpirv-Offset-10213).
    pub allow_offset_texture_operand: bool,
}

impl ValOptions {
    /// The options a module with these requirements needs: exactly the relaxations its
    /// required features enable. (L3 instead takes them from the profile,
    /// `DeviceProfile::spirv_validation`.)
    pub fn for_requirements(r: &Requirements) -> ValOptions {
        ValOptions::for_features(|f| r.features.contains(&f))
    }

    fn for_features(has: impl Fn(VkFeature) -> bool) -> ValOptions {
        ValOptions {
            scalar_block_layout: has(VkFeature::ScalarBlockLayout),
            uniform_buffer_standard_layout: has(VkFeature::UniformBufferStandardLayout),
            allow_localsizeid: has(VkFeature::Maintenance4),
            allow_offset_texture_operand: has(VkFeature::Maintenance8),
        }
    }

    #[cfg(test)]
    fn args(self) -> Vec<&'static str> {
        let mut out = Vec::new();
        for (on, arg) in [
            (self.scalar_block_layout, "--scalar-block-layout"),
            (
                self.uniform_buffer_standard_layout,
                "--uniform-buffer-standard-layout",
            ),
            (self.allow_localsizeid, "--allow-localsizeid"),
            (
                self.allow_offset_texture_operand,
                "--allow-offset-texture-operand",
            ),
        ] {
            if on {
                out.push(arg);
            }
        }
        out
    }
}

/// Run `spirv-val --target-env <env>` on `words` with no relaxations.
#[cfg(test)]
pub fn spirv_val(words: &[u32], env: TargetEnv) -> Result<(), String> {
    spirv_val_with(words, env, ValOptions::default())
}

/// Run `spirv-val --target-env <env>` with `opts` on `words`. The error is the validator's
/// diagnostic (or the launch failure).
#[cfg(test)]
pub fn spirv_val_with(words: &[u32], env: TargetEnv, opts: ValOptions) -> Result<(), String> {
    metal2vulkan_devtools::spirv::spirv_val(words, env.arg(), &opts.args())
        .map_err(L3Failure::into_text)
}

/// A link table numbering every symbol of `r` densely per kind, descriptor set 0 for every
/// resource and component 0 for every packed varying. Tests use it where no pipeline link
/// exists; it assigns one location per varying.
pub fn link_dense(r: &RelocatableModule) -> BTreeMap<Symbol, u32> {
    let mut table = BTreeMap::new();
    let (mut binding, mut location, mut spec) = (0u32, 0u32, 0u32);
    let bump = |n: &mut u32| {
        let v = *n;
        *n = n.saturating_add(1);
        v
    };
    for (sym, _) in &r.relocs {
        if table.contains_key(sym) {
            continue;
        }
        let n = match sym {
            Symbol::DescriptorSet(_) | Symbol::Component(_) => 0,
            Symbol::Binding(_) => bump(&mut binding),
            Symbol::Location(_) => bump(&mut location),
            Symbol::SpecId(_) => bump(&mut spec),
        };
        table.insert(sym.clone(), n);
    }
    table
}

/// L3 for a finished module on `profile`: the owned verifier (every rule, requirements ⊆ profile),
/// serialization (`serialize`), a dense link ([`link_dense`]), and `spirv-val`
/// under Vulkan 1.2 and the profile's environment with the profile's layout relaxations. Returns
/// the linked words, or the first failure with a disassembly.
#[cfg(test)]
pub fn check_valid(m: TypedModule, profile: &DeviceProfile) -> Result<Vec<u32>, String> {
    let mut meter = Meter::new(&Budget::default());
    crate::spirv::verify::check(&m, profile, &mut meter)
        .map_err(|e| format!("owned verifier: {e}"))?;
    let r = serialize(m).map_err(|e| format!("serialize: {e}"))?;
    let words = relocate(&r, &link_dense(&r)).map_err(|e| format!("relocate: {e}"))?;
    check_words_valid(&words, &r.requirements, profile)?;
    Ok(words)
}

/// A finished module's derived device requirements.
#[cfg(test)]
pub fn requirements(m: &TypedModule) -> &Requirements {
    &m.requirements
}

/// [`check_valid`] for already linked words: requirements ⊆ profile, then `spirv-val` under
/// Vulkan 1.2 and the profile's environment with the profile's layout relaxations.
#[cfg(test)]
pub fn check_words_valid(
    words: &[u32],
    requirements: &Requirements,
    profile: &DeviceProfile,
) -> Result<(), String> {
    let exceeds = |c| format!("requirements exceed the profile: {c:?}");
    profile.check(requirements).map_err(exceeds)?;
    let misread = misread_adds(words);
    if !misread.is_empty() {
        return Err(format!(
            "a 64-bit add of a constant whose low word reads as a negative number: {}",
            misread.join(", ")
        ));
    }
    let plan = profile.spirv_validation();
    metal2vulkan_devtools::spirv::check_l3(
        words,
        &plan.target_envs,
        &plan.relaxations,
        &plan.relaxations.join(" "),
        &format!("{requirements:?}"),
    )
    .map_err(|failure| failure.to_string())
}

/// The 64-bit adds of `words` that take a constant in `[2^31, 2^32)` in a lane: an `OpIAdd` of one,
/// an `OpISub` of one or of its negative, and an access chain with one as an index. Such a constant
/// fits in 32 bits, and a driver that reads those as signed adds 4 GiB less: AMD's for Windows did
/// so with the address bias 2^31, so an address takes its offset by words
/// (`lower::access::psb::add_slot_offset`). A 32-bit constant widened by `OpUConvert` counts, as a
/// compiler folds it. [`check_words_valid`] refuses a module that has one.
#[cfg(test)]
fn misread_adds(words: &[u32]) -> Vec<String> {
    use crate::spv::Op;
    // The width of each integer type's lanes, and each integer constant's lanes with their width.
    let mut widths = BTreeMap::new();
    let mut constants: BTreeMap<u32, (u32, Vec<u64>)> = BTreeMap::new();
    let mut found = Vec::new();
    let mut rest = words.get(5..).unwrap_or_default();
    while let Some(&first) = rest.first() {
        let Some((inst, after)) = rest.split_at_checked(((first >> 16) as usize).max(1)) else {
            break;
        };
        rest = after;
        let ops = &inst[1..];
        let is = |op: Op| first & 0xffff == op as u32;
        let misread = |lane: u64| (1 << 31..1 << 32).contains(&lane);
        let lanes = |id: &u32| match constants.get(id) {
            Some((64, lanes)) => lanes.as_slice(),
            _ => &[],
        };
        let added = |id: &&u32| lanes(id).iter().any(|&lane| misread(lane));
        let subtracted =
            |id: &&u32| added(id) || lanes(id).iter().any(|lane| misread(lane.wrapping_neg()));
        let hit = if is(Op::IAdd) {
            ops[2..4].iter().find(added)
        } else if is(Op::ISub) {
            ops[3..4].iter().find(subtracted)
        } else if is(Op::AccessChain) || is(Op::InBoundsAccessChain) || is(Op::PtrAccessChain) {
            ops[3..].iter().find(added)
        } else {
            None
        };
        if let Some(id) = hit {
            found.push(format!("%{} of {:x?}", ops[1], constants[id].1));
        }
        if is(Op::TypeInt) {
            widths.insert(ops[0], ops[1]);
        } else if is(Op::TypeVector) {
            if let Some(&width) = widths.get(&ops[1]) {
                widths.insert(ops[0], width);
            }
        } else if is(Op::Constant) {
            if let Some(&width @ (32 | 64)) = widths.get(&ops[0]) {
                let high = ops.get(3).copied().unwrap_or(0);
                let value = u64::from(ops[2]) | u64::from(high) << 32;
                constants.insert(ops[1], (width, vec![value]));
            }
        } else if is(Op::ConstantComposite) {
            if let Some(&width) = widths.get(&ops[0]) {
                let parts = ops[2..].iter().filter_map(|id| constants.get(id));
                let lanes = parts.flat_map(|(_, lanes)| lanes.clone()).collect();
                constants.insert(ops[1], (width, lanes));
            }
        } else if is(Op::UConvert) && widths.get(&ops[0]) == Some(&64) {
            if let Some((32, lanes)) = constants.get(&ops[2]) {
                let lanes = lanes.clone();
                constants.insert(ops[1], (64, lanes));
            }
        }
    }
    found
}

/// [`check_valid`], panicking with the failure. Every test that produces SPIR-V for a profile uses
/// it.
#[cfg(test)]
#[track_caller]
pub fn assert_valid(m: TypedModule, profile: &DeviceProfile) -> Vec<u32> {
    match check_valid(m, profile) {
        Ok(words) => words,
        Err(e) => panic!("L3 rejected the module: {e}"),
    }
}

/// The committed device profiles (`validation/profiles/*.json`, read-only) a test of the
/// translator goes over, sorted by file stem: of those that share a fingerprint, which covers
/// everything of a profile a translation reads, the one with the shortest stem, the first of
/// equals ([`every_committed_profile`] has them all). Derived once per test process, since
/// deriving a device computes its fingerprint and a test may ask for the profiles once per case it
/// checks (a sixth of such a test's time).
pub fn committed_profiles() -> Result<Vec<(String, DeviceProfile)>, String> {
    static DISTINCT: OnceLock<Result<Vec<(String, DeviceProfile)>, String>> = OnceLock::new();
    DISTINCT
        .get_or_init(|| {
            let mut all = every_committed_profile()?;
            all.sort_by_key(|(stem, _)| stem.len());
            let mut seen = std::collections::BTreeSet::new();
            all.retain(|(_, profile)| seen.insert(profile.fingerprint()));
            all.sort_by(|a, b| a.0.cmp(&b.0));
            Ok(all)
        })
        .clone()
}

/// Every committed device profile, derived through `Device::from_queries`, sorted by file stem.
pub fn every_committed_profile() -> Result<Vec<(String, DeviceProfile)>, String> {
    let mut out = Vec::new();
    for (stem, desc) in committed_descriptions()? {
        let dev = Device::from_queries(desc.clone()).map_err(|e| format!("{stem}: {e}"))?;
        out.push((stem.clone(), dev.profile().clone()));
    }
    Ok(out)
}

/// For each of `profiles`, the position of the first one with its fingerprint: its own, or an
/// earlier one's. A table with a column for every committed profile compiles on that first one
/// alone, and its cell is the later one's too.
#[cfg(test)]
pub fn first_of_each_compile<'a>(
    profiles: impl IntoIterator<Item = &'a DeviceProfile>,
) -> Vec<usize> {
    let mut seen = std::collections::BTreeMap::new();
    (profiles.into_iter().enumerate())
        .map(|(at, profile)| *seen.entry(profile.fingerprint()).or_insert(at))
        .collect()
}

/// [`committed_profiles`] that take threadgroup memory: those with
/// `shaderZeroInitializeWorkgroupMemory`, since a function's threadgroup memory starts at zero and
/// a profile without it refuses every function that uses threadgroup memory
/// (`Unsupported{ZeroedThreadgroupMemory}`, `tests::engine_zeroed_threadgroup`).
#[cfg(test)]
pub fn threadgroup_profiles() -> Result<Vec<(String, DeviceProfile)>, String> {
    let mut out = committed_profiles()?;
    out.retain(|(_, p)| zeroes_threadgroup_memory(p));
    Ok(out)
}

/// Whether `p` takes threadgroup memory ([`threadgroup_profiles`]).
#[cfg(test)]
pub fn zeroes_threadgroup_memory(p: &DeviceProfile) -> bool {
    (p.fields().enabled.features).contains(&VkFeature::ShaderZeroInitializeWorkgroupMemory)
}

/// Whether `e` is `p`'s refusal of threadgroup memory: `Unsupported{ZeroedThreadgroupMemory}` on a
/// profile that does not take it ([`zeroes_threadgroup_memory`]).
#[cfg(test)]
pub fn refuses_threadgroup_memory(e: &crate::error::Error, p: &DeviceProfile) -> bool {
    let zeroed = crate::error::Feature::ZeroedThreadgroupMemory;
    matches!(e, crate::error::Error::Unsupported(u) if u.feature == zeroed)
        && !zeroes_threadgroup_memory(p)
}

/// Every committed device description (`validation/profiles/*.json`, read-only) with its file
/// stem, sorted by stem, read and parsed once per test process: a test may derive the profiles
/// once per case it checks, and parsing the files each time was a fifth of such a test's time.
pub(crate) fn committed_descriptions() -> Result<&'static [(String, DeviceDescription)], String> {
    static DESCRIPTIONS: OnceLock<Result<Vec<(String, DeviceDescription)>, String>> =
        OnceLock::new();
    DESCRIPTIONS
        .get_or_init(|| {
            let dir = metal2vulkan_devtools::profiles_dir();
            let entries = std::fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
            let mut out = Vec::new();
            for e in entries {
                let path = e.map_err(|e| format!("{}: {e}", dir.display()))?.path();
                if path.extension().is_none_or(|x| x != "json") {
                    continue;
                }
                let stem = path
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default();
                let text = std::fs::read_to_string(&path)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
                let desc = DeviceDescription::from_khronos_json(&text, None)
                    .map_err(|e| format!("{stem}: {e}"))?;
                out.push((stem, desc));
            }
            out.sort_by(|a, b| a.0.cmp(&b.0));
            Ok(out)
        })
        .as_deref()
        .map_err(String::clone)
}

/// The committed MoltenVK captures, MoltenVK 1.4.2 on the Apple M3 Max under macOS 27.0.1: a test
/// that singles out MoltenVK's answers among the committed profiles expects them of each.
pub const MOLTENVK_CAPTURES: [&str; 1] = ["moltenvk-m3"];

/// Whether the committed profile `stem` is one of [`MOLTENVK_CAPTURES`].
pub fn is_moltenvk_capture(stem: &str) -> bool {
    MOLTENVK_CAPTURES.contains(&stem)
}

/// The kind a hand-built module's image resource is bound under: a set-1 array's, as every
/// texture's is under the identity domains. The builder and the serializer read the variable's
/// type, not the class, so the 2D float sampled class serves any image.
pub fn heap_image() -> crate::pipeline::sym::ResourceKind {
    use crate::pipeline::sym::{
        HandleClass, ImageAccess, ImageDim, ImageHandleClass, ResourceKind, SampledType,
        StorageFormatClass,
    };
    ResourceKind::Heap(HandleClass::Image(ImageHandleClass {
        dim: ImageDim::D2,
        arrayed: false,
        multisampled: false,
        sampled_type: SampledType::Float,
        depth_compare: false,
        access: ImageAccess::Sampled,
        format: StorageFormatClass::NotStorage,
    }))
}

/// The kind a hand-built module's sampler resource is bound under: the set-1 sampler array's of
/// samples without comparison, of a float texture.
pub fn heap_sampler() -> crate::pipeline::sym::ResourceKind {
    use crate::pipeline::sym::{HandleClass, ResourceKind};
    ResourceKind::Heap(HandleClass::Sampler {
        compare: false,
        integer: false,
    })
}

#[cfg(test)]
mod tests {
    use super::misread_adds;
    use crate::spv::Op;

    /// The instruction `op` with `operands`.
    fn inst(op: Op, operands: &[u32]) -> Vec<u32> {
        let mut words = vec![(operands.len() as u32 + 1) << 16 | op as u32];
        words.extend_from_slice(operands);
        words
    }

    /// How many adds [`misread_adds`] finds in `body` after a header and the constants its rule
    /// tells apart: `%1` u32, `%2` u64, `%3` a u64 no constant is; the u64 `%10` 2^31 - 1, `%11`
    /// 2^31, `%12` 2^32 - 1, `%13` 2^32, `%14` -2^31; the u32 `%15` 2^31, widened as `%16`; and of
    /// the vector `%4` of two u64 `%17` (2^31 - 1, 2^32) and `%18` (2^32, 2^31).
    fn found(body: &[u32]) -> usize {
        let mut words = vec![0; 5];
        words.extend(inst(Op::TypeInt, &[1, 32, 0]));
        words.extend(inst(Op::TypeInt, &[2, 64, 0]));
        for (id, value) in [
            (10, (1 << 31) - 1),
            (11, 1 << 31),
            (12, (1 << 32) - 1),
            (13, 1 << 32),
            (14, (1u64 << 31).wrapping_neg()),
        ] {
            words.extend(inst(
                Op::Constant,
                &[2, id, value as u32, (value >> 32) as u32],
            ));
        }
        words.extend(inst(Op::Constant, &[1, 15, 1 << 31]));
        words.extend(inst(Op::UConvert, &[2, 16, 15]));
        words.extend(inst(Op::TypeVector, &[4, 2, 2]));
        words.extend(inst(Op::ConstantComposite, &[4, 17, 10, 13]));
        words.extend(inst(Op::ConstantComposite, &[4, 18, 13, 11]));
        words.extend_from_slice(body);
        misread_adds(&words).len()
    }

    #[test]
    fn a_64_bit_add_of_a_constant_with_bit_31_set_is_found() {
        let of = |op, id| found(&inst(op, &[2, 20, 3, id]));
        for (id, added, subtracted) in [
            (3, 0, 0),
            (10, 0, 0),
            (11, 1, 1),
            (12, 1, 1),
            (13, 0, 0),
            (14, 0, 1),
            (16, 1, 1),
            (17, 0, 0),
            (18, 1, 1),
        ] {
            assert_eq!(of(Op::IAdd, id), added, "add of %{id}");
            assert_eq!(
                found(&inst(Op::IAdd, &[2, 20, id, 3])),
                added,
                "add to %{id}"
            );
            assert_eq!(of(Op::ISub, id), subtracted, "subtraction of %{id}");
            assert_eq!(of(Op::PtrAccessChain, id), added, "access chain at %{id}");
        }
        assert_eq!(
            found(&inst(Op::ISub, &[2, 20, 11, 3])),
            0,
            "a constant's subtraction"
        );
        assert_eq!(found(&inst(Op::IAdd, &[1, 20, 15, 15])), 0, "a 32-bit add");
        assert_eq!(found(&inst(Op::BitwiseAnd, &[2, 20, 3, 12])), 0, "no add");
    }
}
