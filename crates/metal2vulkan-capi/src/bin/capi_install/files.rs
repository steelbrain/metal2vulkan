//! What is installed, and where.

use std::fs;
use std::path::{Path, PathBuf};

use crate::build::Built;
use crate::Words;

const MAJOR: &str = env!("CARGO_PKG_VERSION_MAJOR");
const MINOR: &str = env!("CARGO_PKG_VERSION_MINOR");
const VERSION: &str = env!("CARGO_PKG_VERSION");

/// The license files of the repository's root.
const LICENSES: [&str; 4] = [
    "LICENSE",
    "LICENSE-GPL-2.0",
    "LICENSE-GPL-3.0",
    "LICENSE-LGPL-3.0",
];

/// How a target names its libraries.
enum Names {
    /// The shared library, and the name programs load it by.
    Unix {
        shared: String,
        loaded: String,
    },
    Windows {
        import: String,
    },
}

/// The installed files, each with its size.
struct Prefix<'a> {
    dir: &'a Path,
    files: Vec<(String, u64)>,
}

impl Prefix<'_> {
    /// The path of `file`, its directory made.
    fn place(&self, file: &str) -> Result<PathBuf, Words> {
        let path = self.dir.join(file);
        let dir = path.parent().unwrap_or(self.dir);
        fs::create_dir_all(dir).map_err(|error| format!("{}: {error}", dir.display()))?;
        // A file of an earlier install: written anew, since a program may have it mapped.
        if path.symlink_metadata().is_ok() {
            fs::remove_file(&path).map_err(|error| format!("{}: {error}", path.display()))?;
        }
        Ok(path)
    }

    fn write(&mut self, file: &str, text: &str) -> Result<(), Words> {
        let path = self.place(file)?;
        fs::write(&path, text).map_err(|error| format!("{}: {error}", path.display()))?;
        self.files.push((file.to_owned(), text.len() as u64));
        Ok(())
    }

    fn copy(&mut self, from: &Path, file: &str) -> Result<(), Words> {
        let path = self.place(file)?;
        let size = fs::copy(from, &path)
            .map_err(|error| format!("{} to {}: {error}", from.display(), path.display()))?;
        self.files.push((file.to_owned(), size));
        Ok(())
    }

    /// `file`, a name in its directory for `to`.
    #[cfg(unix)]
    fn link(&mut self, to: &str, file: &str) -> Result<(), Words> {
        let path = self.place(file)?;
        std::os::unix::fs::symlink(to, &path)
            .map_err(|error| format!("{}: {error}", path.display()))?;
        self.files.push((format!("{file} -> {to}"), 0));
        Ok(())
    }

    /// Windows makes symbolic links for an administrator alone, and its libraries need none.
    #[cfg(not(unix))]
    fn link(&mut self, to: &str, file: &str) -> Result<(), Words> {
        Err(format!("{file}: no link to {to} on this system"))
    }
}

/// Installs `built` under `prefix`; the files and their sizes.
pub fn install(prefix: &Path, built: &Built, notices: &str) -> Result<Vec<(String, u64)>, Words> {
    let crate_dir = built.root.join("crates/metal2vulkan-capi");
    let mut to = Prefix {
        dir: prefix,
        files: Vec::new(),
    };
    to.copy(
        &crate_dir.join("include/metal2vulkan.h"),
        "include/metal2vulkan.h",
    )?;
    let names = if built.target.contains("-windows-") {
        let import = built
            .import
            .as_ref()
            .ok_or("cargo built no import library")?;
        let name = file_name(import)?;
        to.copy(&built.shared, "bin/metal2vulkan.dll")?;
        to.copy(import, &format!("lib/{name}"))?;
        Names::Windows { import: name }
    } else {
        let (shared, loaded, linked) = if built.target.contains("-apple-") {
            (
                format!("libmetal2vulkan.{VERSION}.dylib"),
                format!("libmetal2vulkan.{MAJOR}.{MINOR}.dylib"),
                "libmetal2vulkan.dylib".to_owned(),
            )
        } else {
            (
                format!("libmetal2vulkan.so.{VERSION}"),
                format!("libmetal2vulkan.so.{MAJOR}.{MINOR}"),
                "libmetal2vulkan.so".to_owned(),
            )
        };
        to.copy(&built.shared, &format!("lib/{shared}"))?;
        to.link(&shared, &format!("lib/{loaded}"))?;
        to.link(&loaded, &format!("lib/{linked}"))?;
        Names::Unix { shared, loaded }
    };
    let archive = file_name(&built.archive)?;
    to.copy(&built.archive, &format!("lib/{archive}"))?;
    to.write(
        "lib/pkgconfig/metal2vulkan.pc",
        &pkg_config(&names, &built.natives),
    )?;
    to.write(
        "lib/cmake/metal2vulkan/metal2vulkan-config.cmake",
        &cmake(&names, &archive, &built.natives),
    )?;
    to.write(
        "lib/cmake/metal2vulkan/metal2vulkan-config-version.cmake",
        &cmake_version(),
    )?;
    to.copy(
        &crate_dir.join("examples/compute.c"),
        "share/metal2vulkan/examples/compute.c",
    )?;
    for license in LICENSES {
        to.copy(
            &built.root.join(license),
            &format!("share/metal2vulkan/{license}"),
        )?;
    }
    to.write("share/metal2vulkan/THIRD-PARTY-NOTICES", notices)?;
    Ok(to.files)
}

fn file_name(path: &Path) -> Result<String, Words> {
    let name = path.file_name().ok_or("a library without a name")?;
    Ok(name.to_string_lossy().into_owned())
}

/// The pkg-config file. Its paths follow the file, so that the prefix can be moved.
fn pkg_config(names: &Names, natives: &[String]) -> String {
    // A GNU or LLVM linker takes `-lmetal2vulkan` for `libmetal2vulkan.dll.a` too; MSVC's wants the
    // file.
    let libs = match names {
        Names::Windows { import } if import.ends_with(".lib") => format!("${{libdir}}/{import}"),
        _ => "-L${libdir} -lmetal2vulkan".to_owned(),
    };
    format!(
        "prefix=${{pcfiledir}}/../..\n\
         libdir=${{prefix}}/lib\n\
         includedir=${{prefix}}/include\n\
         \n\
         Name: metal2vulkan\n\
         Description: Metal shaders on Vulkan\n\
         URL: {}\n\
         Version: {VERSION}\n\
         Cflags: -I${{includedir}}\n\
         Libs: {libs}\n\
         Libs.private: {}\n",
        env!("CARGO_PKG_REPOSITORY"),
        natives.join(" "),
    )
}

/// The CMake package: the targets `metal2vulkan::metal2vulkan`, the shared library, and
/// `metal2vulkan::static`.
fn cmake(names: &Names, archive: &str, natives: &[String]) -> String {
    let shared = match names {
        Names::Unix { shared, loaded } => {
            // On macOS the library says its own name; `IMPORTED_SONAME` is then what links record.
            let soname = match loaded.ends_with(".dylib") {
                true => format!("@rpath/{loaded}"),
                false => loaded.clone(),
            };
            format!(
                "    IMPORTED_LOCATION \"${{_metal2vulkan_prefix}}/lib/{shared}\"\n    \
                 IMPORTED_SONAME \"{soname}\"\n"
            )
        }
        Names::Windows { import } => format!(
            "    IMPORTED_LOCATION \"${{_metal2vulkan_prefix}}/bin/metal2vulkan.dll\"\n    \
             IMPORTED_IMPLIB \"${{_metal2vulkan_prefix}}/lib/{import}\"\n"
        ),
    };
    // A word that begins with `/` is a path to CMake, and MSVC takes `-` for it as well.
    let natives: Vec<String> = (natives.iter())
        .map(|native| match native.strip_prefix('/') {
            Some(option) => format!("-{option}"),
            None => native.clone(),
        })
        .collect();
    format!(
        "# The package's place follows this file, so that the prefix can be moved.\n\
         get_filename_component(_metal2vulkan_prefix \"${{CMAKE_CURRENT_LIST_DIR}}/../../..\" ABSOLUTE)\n\
         if(NOT TARGET metal2vulkan::metal2vulkan)\n  \
           add_library(metal2vulkan::metal2vulkan SHARED IMPORTED)\n  \
           set_target_properties(metal2vulkan::metal2vulkan PROPERTIES\n\
         {shared}    \
             INTERFACE_INCLUDE_DIRECTORIES \"${{_metal2vulkan_prefix}}/include\")\n  \
           add_library(metal2vulkan::static STATIC IMPORTED)\n  \
           set_target_properties(metal2vulkan::static PROPERTIES\n    \
             IMPORTED_LOCATION \"${{_metal2vulkan_prefix}}/lib/{archive}\"\n    \
             INTERFACE_INCLUDE_DIRECTORIES \"${{_metal2vulkan_prefix}}/include\"\n    \
             INTERFACE_LINK_LIBRARIES \"{}\")\n\
         endif()\n\
         unset(_metal2vulkan_prefix)\n",
        natives.join(";"),
    )
}

/// The versions a `find_package` may ask for: this one's minor version, no later than it.
fn cmake_version() -> String {
    format!(
        "set(PACKAGE_VERSION \"{VERSION}\")\n\
         if(PACKAGE_FIND_VERSION VERSION_GREATER PACKAGE_VERSION)\n  \
           set(PACKAGE_VERSION_COMPATIBLE FALSE)\n\
         elseif(\"${{PACKAGE_FIND_VERSION_MAJOR}}.${{PACKAGE_FIND_VERSION_MINOR}}\" STREQUAL \"{MAJOR}.{MINOR}\")\n  \
           set(PACKAGE_VERSION_COMPATIBLE TRUE)\n\
         else()\n  \
           set(PACKAGE_VERSION_COMPATIBLE FALSE)\n\
         endif()\n\
         if(PACKAGE_FIND_VERSION VERSION_EQUAL PACKAGE_VERSION)\n  \
           set(PACKAGE_VERSION_EXACT TRUE)\n\
         endif()\n"
    )
}
