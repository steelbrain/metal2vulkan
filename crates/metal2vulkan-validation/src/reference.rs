//! The Metal reference each case is judged against.
//!
//! **The reference environment is data** ([`References`], `references/metal.json`):
//! the Metal environment whose answers are the reference (the Apple M3 Max), with its declared
//! identity.
//! An environment's ID is produced from its identity ([`MetalIdentity::environment_id`]), so
//! identical hosts share one environment, and another host of the same identity is one more host,
//! never another entry.
//!
//! **Which row judges a case** ([`Judge::judging`]): the reference environment's current row, when
//! it recorded the declared identity. Every reader of a candidate row's Metal dependency (the
//! evidence census and coverage) judges by this one row, through the one currency rule
//! (`index::candidate_staleness`): the rule checks the Metal row's input and output, not its
//! environment.
//!
//! **The declared identity is evidence about the machine**: the device, GPU cores, macOS version
//! and build, Xcode build and Metal toolchain. A host of another identity cannot record under the
//! reference's ID ([`admit_recording`]). The reference's rows recorded before the oracle recorded
//! its toolchain state only the device and the OS; they are held to those.

use crate::case::AuthoredCase;
use crate::metal::ORACLE_ABI;
use crate::observation::{MetalObservation, ReferenceGap};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// A Metal environment's identity: the device, the OS, and the toolchain the oracle compiles with.
/// The Metal oracle records it in each row's `environment` (`metal::platform::environment`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetalIdentity {
    /// `MTLDevice.name`.
    pub device: String,
    /// The GPU's core count (the AGX accelerator's `gpu-core-count`).
    pub gpu_cores: u32,
    /// macOS's version (`sw_vers -productVersion`).
    pub os: String,
    /// macOS's build (`sw_vers -buildVersion`).
    pub os_build: String,
    /// Xcode's build (`xcodebuild -version`).
    pub xcode_build: String,
    /// The Metal toolchain (`xcrun metal --version`, its first line).
    pub metal_toolchain: String,
}

/// The identity members a legacy row records, which every row must record: the device and the OS.
const RECORDED_ALWAYS: [&str; 2] = ["device", "os"];

impl MetalIdentity {
    /// The environment ID the identity produces: the device's words in lower case joined by `-`,
    /// then `-macos` and the OS version (`Apple M3 Max`, `26.7`: `apple-m3-max-macos26.7`).
    pub fn environment_id(&self) -> String {
        let device = self
            .device
            .split_whitespace()
            .map(str::to_ascii_lowercase)
            .collect::<Vec<_>>()
            .join("-");
        format!("{device}-macos{}", self.os)
    }

    fn members(&self) -> [(&'static str, Value); 6] {
        [
            ("device", Value::from(self.device.clone())),
            ("gpu_cores", Value::from(self.gpu_cores)),
            ("os", Value::from(self.os.clone())),
            ("os_build", Value::from(self.os_build.clone())),
            ("xcode_build", Value::from(self.xcode_build.clone())),
            ("metal_toolchain", Value::from(self.metal_toolchain.clone())),
        ]
    }

    /// The identity a row's `environment` records, when it records every member.
    pub fn recorded(environment: &Value) -> Option<MetalIdentity> {
        let text = |member: &str| Some(environment.get(member)?.as_str()?.to_string());
        Some(MetalIdentity {
            device: text("device")?,
            gpu_cores: u32::try_from(environment.get("gpu_cores")?.as_u64()?).ok()?,
            os: text("os")?,
            os_build: text("os_build")?,
            xcode_build: text("xcode_build")?,
            metal_toolchain: text("metal_toolchain")?,
        })
    }

    /// The identity a row's `environment` records, as the JSON members the oracle writes.
    pub fn record(&self) -> serde_json::Map<String, Value> {
        self.members()
            .into_iter()
            .map(|(member, value)| (member.to_string(), value))
            .collect()
    }

    /// Each member a row's `environment` records otherwise than `self` declares, as `member:
    /// declared (recorded)`; a member it does not record is a difference when `strict`, and the
    /// device and the OS always (every row records them).
    pub fn differences(&self, environment: &Value, strict: bool) -> Vec<String> {
        self.members()
            .into_iter()
            .filter_map(|(member, declared)| match environment.get(member) {
                Some(recorded) if *recorded == declared => None,
                Some(recorded) => Some(format!("{member}: {declared} ({recorded})")),
                None if strict || RECORDED_ALWAYS.contains(&member) => {
                    Some(format!("{member}: {declared} (unrecorded)"))
                }
                None => None,
            })
            .collect()
    }
}

/// The GPU's core count in what `ioreg -r -c AGXAccelerator -d 1` prints (`"gpu-core-count" =
/// 40`): one count, however many accelerator entries state it.
pub fn parse_gpu_cores(ioreg: &str) -> Result<u32, String> {
    let counts = ioreg
        .lines()
        .filter_map(|line| line.trim().strip_prefix("\"gpu-core-count\""))
        .map(|rest| {
            rest.trim()
                .strip_prefix('=')
                .map(str::trim)
                .and_then(|count| count.parse::<u32>().ok())
                .ok_or_else(|| format!("ioreg states gpu-core-count as {rest:?}"))
        })
        .collect::<Result<BTreeSet<_>, _>>()?;
    match counts.into_iter().collect::<Vec<_>>()[..] {
        [count] => Ok(count),
        [] => Err("ioreg states no AGX accelerator's gpu-core-count".into()),
        ref counts => Err(format!("ioreg states several GPU core counts {counts:?}")),
    }
}

/// The Xcode build in an Xcode's `version.plist` (its `ProductBuildVersion`).
pub fn parse_xcode_build(plist: &str) -> Result<String, String> {
    let (_, after) = plist
        .split_once("<key>ProductBuildVersion</key>")
        .ok_or("version.plist states no ProductBuildVersion")?;
    after
        .trim_start()
        .strip_prefix("<string>")
        .and_then(|value| value.split_once("</string>"))
        .map(|(build, _)| build.trim().to_string())
        .filter(|build| !build.is_empty())
        .ok_or_else(|| "version.plist's ProductBuildVersion is not a string".into())
}

/// The Metal toolchain `metal --version` names: its first line (`Apple metal version 32023.921
/// (metalfe-32023.921.6)`). The lines after it name the host's target triple, which the OS
/// version already states.
pub fn parse_metal_toolchain(version: &str) -> Result<String, String> {
    version
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .filter(|line| line.contains("metal version"))
        .map(str::to_string)
        .ok_or_else(|| format!("metal --version printed no version: {version:?}"))
}

/// Refuse to record a Metal row under `environment_id` on a host whose identity `live` is not the
/// one `references` declares for it, member for member: a reference environment's rows come from
/// hosts of its identity alone, so no row of one host stands for another. An environment the list
/// does not name is never a reference, and records on any host.
pub fn admit_recording(
    references: &References,
    environment_id: &str,
    live: &MetalIdentity,
) -> Result<(), String> {
    let Some(declared) = references.declared(environment_id) else {
        return Ok(());
    };
    let differences = declared.differences(&Value::Object(live.record()), true);
    if differences.is_empty() {
        return Ok(());
    }
    Err(format!(
        "this host is not the Metal reference environment {environment_id} that references/metal.json \
         declares (declared (this host)): {}; record under this host's own environment ID {} \
         or update the list with a new measurement",
        differences.join(", "),
        live.environment_id()
    ))
}

/// A Metal environment the reference list names: its ID and its declared identity.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReferenceEnvironment {
    pub environment_id: String,
    pub identity: MetalIdentity,
}

impl ReferenceEnvironment {
    fn check(&self) -> Result<(), String> {
        let id = &self.environment_id;
        if id.trim().is_empty() || id.contains(['@', '+']) || id.contains(char::is_whitespace) {
            return Err(format!(
                "{id:?}: an environment ID has no whitespace, '@', or '+'"
            ));
        }
        let produced = self.identity.environment_id();
        if *id != produced {
            return Err(format!(
                "{id:?}: its identity produces the ID {produced:?}; an environment's ID is its \
                 identity's"
            ));
        }
        Ok(())
    }
}

/// The committed reference list (`references/metal.json`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct References {
    /// The reference environment.
    pub primary: ReferenceEnvironment,
}

impl References {
    /// The reference environment's ID is its identity's.
    pub fn check(&self) -> Result<(), String> {
        self.primary
            .check()
            .map_err(|error| format!("Metal reference list: {error}"))
    }

    /// `references/metal.json`.
    pub fn committed_path() -> PathBuf {
        metal2vulkan_devtools::validation_dir()
            .join("references")
            .join("metal.json")
    }

    /// The reference list at `path`, checked.
    pub fn load(path: &Path) -> Result<References, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|error| format!("read {}: {error}", path.display()))?;
        let references: References =
            serde_json::from_str(&text).map_err(|error| format!("{}: {error}", path.display()))?;
        references
            .check()
            .map_err(|error| format!("{}: {error}", path.display()))?;
        Ok(references)
    }

    /// The declared identity of the environment `environment_id`, when it is the reference.
    pub fn declared(&self, environment_id: &str) -> Option<&MetalIdentity> {
        (self.primary.environment_id == environment_id).then_some(&self.primary.identity)
    }
}

/// Which Metal row judges a case ([`Judge::judging`]).
pub struct Judge<'a> {
    references: &'a References,
}

impl<'a> Judge<'a> {
    pub fn new(references: &'a References) -> Judge<'a> {
        Judge { references }
    }

    /// The Metal row a case is judged against, among `current`, its rows current under this
    /// oracle: the reference's, when it recorded the declared identity, held to its device and OS
    /// (rows recorded before the oracle recorded the toolchain state only those).
    pub fn judging<'m>(&self, current: &[&'m MetalObservation]) -> Option<&'m MetalObservation> {
        let primary = &self.references.primary;
        current.iter().copied().find(|row| {
            row.environment_id == primary.environment_id
                && primary
                    .identity
                    .differences(&row.environment, false)
                    .is_empty()
        })
    }

    /// The reference gap `case` records among its Metal rows `metals`: the reference's, from a row
    /// that recorded its declared identity; no unlisted environment's.
    pub fn reference_gap<'m>(
        &self,
        case: &AuthoredCase,
        metals: impl IntoIterator<Item = &'m MetalObservation>,
    ) -> Option<&'m ReferenceGap> {
        let primary = &self.references.primary;
        metals
            .into_iter()
            .filter(|row| {
                row.environment_id == primary.environment_id
                    && primary
                        .identity
                        .differences(&row.environment, false)
                        .is_empty()
            })
            .find_map(|row| row.reference_gap_for(case, ORACLE_ABI))
    }
}

/// Synthetic reference environments for tests that own their inputs.
#[cfg(test)]
pub(crate) mod testing {
    use super::*;

    /// A Metal identity of `device` under macOS `os`, with fixed toolchain members.
    pub(crate) fn identity(device: &str, os: &str) -> MetalIdentity {
        MetalIdentity {
            device: device.into(),
            gpu_cores: 10,
            os: os.into(),
            os_build: "25A1".into(),
            xcode_build: "27A1".into(),
            metal_toolchain: "Apple metal version 1 (metalfe-1)".into(),
        }
    }

    /// The synthetic reference every test's Metal rows are recorded under unless they say
    /// otherwise.
    pub(crate) fn primary() -> ReferenceEnvironment {
        let identity = identity("Test GPU", "1.0");
        ReferenceEnvironment {
            environment_id: identity.environment_id(),
            identity,
        }
    }

    /// The reference list of [`primary`].
    pub(crate) fn references() -> References {
        References { primary: primary() }
    }

    /// The `environment` a row of `environment` records.
    pub(crate) fn recorded(environment: &ReferenceEnvironment) -> Value {
        Value::Object(environment.identity.record())
    }
}

#[cfg(test)]
mod tests;
