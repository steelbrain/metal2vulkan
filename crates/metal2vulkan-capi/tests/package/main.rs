//! The installed package, as a C program meets it: `capi-install` into an empty directory, then
//! programs in C and C++ compiled against that directory alone, by pkg-config and by CMake, and run.
//! It needs a C and a C++ compiler, pkg-config and CMake.
//!
//! One test, since its parts share one install: cargo builds the libraries for it, in the directory
//! and of the crates the tests themselves were built of.

#![cfg(unix)]

mod dump;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use metal2vulkan_devtools::scratch::Owned;

/// Warnings are errors, in each language's first version the header promises.
const C: [&str; 5] = ["-std=c99", "-Wall", "-Wextra", "-Wpedantic", "-Werror"];
const CPP: [&str; 7] = [
    "-x",
    "c++",
    "-std=c++11",
    "-Wall",
    "-Wextra",
    "-Wpedantic",
    "-Werror",
];

fn told(command: &mut Command) -> Output {
    command
        .output()
        .unwrap_or_else(|error| panic!("{command:?}: {error}"))
}

/// What `command` prints; a failure, with all it said, ends the test.
fn run(command: &mut Command) -> String {
    let output = told(command);
    assert!(
        output.status.success(),
        "{command:?}: {}\n{}{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

fn tool(variable: &str, name: &str) -> Command {
    Command::new(std::env::var_os(variable).unwrap_or_else(|| name.into()))
}

/// The package, and what is built against it.
struct Package {
    prefix: PathBuf,
    crate_dir: PathBuf,
    out: PathBuf,
}

impl Package {
    /// What pkg-config says of the installed package, in words.
    fn pkg_config(&self, args: &[&str]) -> Vec<String> {
        let words = run(tool("PKG_CONFIG", "pkg-config")
            .args(args)
            .arg("metal2vulkan")
            .env("PKG_CONFIG_PATH", self.prefix.join("lib/pkgconfig")));
        words.split_whitespace().map(str::to_owned).collect()
    }

    /// The program of `source`, linked with the shared library and compiled with `flags` as well.
    fn program(&self, name: &str, source: &str, language: &[&str], flags: &[&str]) -> PathBuf {
        let program = self.out.join(name);
        let mut compiler = match language.contains(&"c++") {
            true => tool("CXX", "c++"),
            false => tool("CC", "cc"),
        };
        compiler
            .args(language)
            .args(flags)
            .args(self.pkg_config(&["--cflags"]))
            .arg(self.crate_dir.join(source))
            .args(["-x", "none", "-o"])
            .arg(&program)
            .args(self.pkg_config(&["--libs"]))
            .arg(format!("-Wl,-rpath,{}", self.prefix.join("lib").display()))
            .arg("-pthread");
        run(&mut compiler);
        program
    }
}

/// The names `nm` finds defined and visible in a library.
fn exported(library: &Path, dynamic: bool) -> Vec<String> {
    let mut nm = tool("NM", "nm");
    // On macOS `-g` is what a library exports; an ELF library has a table of its own for that.
    nm.arg("-g");
    if dynamic && cfg!(not(target_vendor = "apple")) {
        nm.arg("-D");
    }
    let text = run(nm.arg(library));
    let mut names: Vec<String> = (text.lines())
        .filter_map(|line| {
            let mut words = line.split_whitespace().rev();
            let (name, kind) = (words.next()?, words.next()?);
            let name = match cfg!(target_vendor = "apple") {
                true => name.strip_prefix('_').unwrap_or(name),
                false => name,
            };
            (kind.len() == 1 && !"Uwv".contains(kind)).then(|| name.to_owned())
        })
        .collect();
    names.sort();
    names.dedup();
    names
}

/// The functions the header declares, sorted.
fn declared(header: &str) -> Vec<String> {
    let mut names: Vec<String> = (header.lines())
        .filter(|line| line.contains("m2v_") && !line.starts_with([' ', '/', '#', '}']))
        .filter_map(|line| {
            let name = &line[line.find("m2v_")?..];
            Some(name[..name.find('(')?].to_owned())
        })
        .filter(|name| name != "m2v_string")
        .collect();
    names.sort();
    names
}

#[test]
fn c_programs_run_on_the_installed_package() {
    let crate_dir = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let public = metal2vulkan_devtools::fixtures_dir();
    let profile = metal2vulkan_devtools::profiles_dir().join("lavapipe.json");
    let scratch = Owned::made("capi-package").unwrap();
    let (first, out) = (scratch.path().join("first"), scratch.path().join("out"));
    std::fs::create_dir(&out).unwrap();

    // The features the workspace's tests are built with, so that cargo builds no crate twice.
    run(Command::new(env!("CARGO_BIN_EXE_capi-install"))
        .arg("--prefix")
        .arg(&first)
        .args(["--profile", "dev", "--", "--all-features"])
        .env("CARGO_RESOLVER_FEATURE_UNIFICATION", "workspace"));
    // The package can be moved: what follows uses it where it was not installed.
    let prefix = scratch.path().join("moved here");
    std::fs::rename(&first, &prefix).unwrap();
    let prefix = std::fs::canonicalize(prefix).unwrap();
    for file in [
        "LICENSE",
        "LICENSE-GPL-2.0",
        "LICENSE-GPL-3.0",
        "LICENSE-LGPL-3.0",
        "examples/compute.c",
    ] {
        assert!(
            prefix.join("share/metal2vulkan").join(file).is_file(),
            "{file}"
        );
    }
    let notices =
        std::fs::read_to_string(prefix.join("share/metal2vulkan/THIRD-PARTY-NOTICES")).unwrap();
    for name in [
        "serde_json ",
        "sha2 ",
        "ash ",
        "std, core, alloc",
        "hashbrown ",
    ] {
        assert!(
            notices.contains(&format!("\n  {name}")),
            "{name} in\n{notices}"
        );
    }

    // What the shared library exports is what the header declares, and nothing else: a Rust program
    // and another Rust library may share a process with it.
    let header = std::fs::read_to_string(prefix.join("include/metal2vulkan.h")).unwrap();
    let declared = declared(&header);
    assert!(declared.len() > 90, "{} functions", declared.len());
    let ending = if cfg!(target_vendor = "apple") {
        "dylib"
    } else {
        "so"
    };
    let library = prefix.join(format!("lib/libmetal2vulkan.{ending}"));
    assert_eq!(exported(&library, true), declared);

    // pkg-config splits words as a shell does, and the directory's name has a space.
    let plain = scratch.path().join("plain");
    std::os::unix::fs::symlink(&prefix, &plain).unwrap();
    let package = Package {
        prefix: plain,
        crate_dir: crate_dir.clone(),
        out: out.clone(),
    };

    // Everything the interface says, in C and in C++, is what the Rust interface says.
    let libraries: Vec<PathBuf> = [
        "debug_info/debug_locals_g.air",
        "engine/air_2_1_front_end.air",
        "engine/ob3_stage_input.air",
        "engine/fbl_fetch_dual.air",
        "engine/ob3_control_point.air",
        "engine/ob3_texture_array.air",
        "engine/ob3_vertex_input.air",
        "forms/arrays_of_pointers.air",
        "forms/references_to_arrays.air",
        "guide/add_arrays.air",
        "metadata/gated_arguments_macos12.air",
        "metadata/held_members_macos11.air",
        "metadata/nested_structs_macos12.air",
        "metadata/placed_by_constants_macos12.air",
        "reflection/old_bindings_12.air",
        "reflection/texture_accesses.air",
    ]
    .map(|name| public.join(name))
    .into();
    let expected = dump::dump(&profile, &libraries);
    for (what, count) in [
        ("\nkind 1\n", 10),
        ("\nkind 2\n", 3),
        ("\nerror NeedsInput\n", 1),
        ("\nslot ", 30),
    ] {
        let found = expected.matches(what).count();
        assert!(found >= count, "{found} of {what:?}");
    }
    for (name, language) in [("dump-c", &C[..]), ("dump-cpp", &CPP[..])] {
        let program = package.program(name, "tests/c/dump.c", language, &[]);
        let printed = run(Command::new(program).arg(&profile).args(&libraries));
        for (c, rust) in printed.lines().zip(expected.lines()) {
            assert!(c == rust, "{name}:\n{c:.400}\nRust:\n{rust:.400}");
        }
        assert_eq!(printed.lines().count(), expected.lines().count(), "{name}");
    }

    // Refusals, NULL everywhere, threads, and every object destroyed: plain, and under the
    // compiler's address, undefined behaviour and, where the system has one, leak checks. The Rust
    // library's memory is the C library's `malloc`, so a leak of its own shows too.
    let add = public.join("guide/add_arrays.air");
    let needs = public.join("engine/ob3_stage_input.air");
    let checked = [
        "-g",
        "-fsanitize=address,undefined",
        "-fno-sanitize-recover=all",
    ];
    for flags in [&[][..], &checked[..]] {
        let checks = flags.len();
        let program = |name: &str| {
            let source = format!("tests/c/{name}.c");
            package.program(&format!("{name}-{checks}"), &source, &C, flags)
        };
        run(&mut Command::new(program("nulls")));
        run(Command::new(program("refusals"))
            .args([&profile, &add])
            .arg("add_arrays")
            .arg(&needs)
            .arg("ob3_stage_input"));
        run(Command::new(program("threads"))
            .args([&profile, &add])
            .arg("add_arrays"));
    }

    // The example, through CMake, with each library.
    let (project, build) = (out.join("project"), out.join("build"));
    std::fs::create_dir(&project).unwrap();
    std::fs::copy(
        prefix.join("share/metal2vulkan/examples/compute.c"),
        project.join("compute.c"),
    )
    .unwrap();
    std::fs::write(
        project.join("CMakeLists.txt"),
        "cmake_minimum_required(VERSION 3.10)\n\
         project(example C)\n\
         find_package(metal2vulkan 0.2 REQUIRED)\n\
         add_executable(shared compute.c)\n\
         target_link_libraries(shared metal2vulkan::metal2vulkan)\n\
         add_executable(static compute.c)\n\
         target_link_libraries(static metal2vulkan::static)\n",
    )
    .unwrap();
    let cmake = || tool("CMAKE", "cmake");
    run(cmake()
        .arg("-S")
        .arg(&project)
        .arg("-B")
        .arg(&build)
        .arg(format!("-DCMAKE_PREFIX_PATH={}", prefix.display())));
    run(cmake().arg("--build").arg(&build));
    let printed = ["shared", "static"].map(|name| {
        run(Command::new(build.join(name))
            .arg(&add)
            .arg("add_arrays")
            .arg(&profile))
    });
    assert!(
        printed[0].contains(" words of SPIR-V, entry point "),
        "{}",
        printed[0]
    );
    assert_eq!(printed[0], printed[1]);
}
