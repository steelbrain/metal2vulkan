//! Names the shared library for the programs that load it: by major and minor version, since a 0.x
//! release breaks at the minor one.

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    let of = |name: &str| std::env::var(name).unwrap_or_default();
    let (major, minor, patch) = (
        of("CARGO_PKG_VERSION_MAJOR"),
        of("CARGO_PKG_VERSION_MINOR"),
        of("CARGO_PKG_VERSION_PATCH"),
    );
    let args = match (
        &*of("CARGO_CFG_TARGET_VENDOR"),
        &*of("CARGO_CFG_TARGET_FAMILY"),
    ) {
        ("apple", _) => vec![
            format!("-Wl,-install_name,@rpath/libmetal2vulkan.{major}.{minor}.dylib"),
            format!("-Wl,-compatibility_version,{major}.{minor}"),
            format!("-Wl,-current_version,{major}.{minor}.{patch}"),
        ],
        (_, "unix") => vec![format!("-Wl,-soname,libmetal2vulkan.so.{major}.{minor}")],
        // A DLL's name is its file's.
        _ => Vec::new(),
    };
    for arg in args {
        println!("cargo::rustc-cdylib-link-arg={arg}");
    }
}
