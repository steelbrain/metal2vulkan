//! Export the project's authored mesh fixtures for an external runtime check.
use metal2vulkan_devtools::metallib::{metallib, wrap, MtlbFunction};
use std::{error::Error, path::Path};

fn export(out: &Path, path: &str, entries: &[(&str, u8, &str)]) -> Result<(), Box<dyn Error>> {
    let source = std::fs::read_to_string(metal2vulkan_devtools::fixtures_dir().join(path))?;
    std::fs::write(out, metallib(&functions(&source, entries)?))?;
    Ok(())
}

fn functions<'a>(
    source: &str,
    entries: &[(&'a str, u8, &str)],
) -> Result<Vec<MtlbFunction<'a>>, Box<dyn Error>> {
    let mut functions = Vec::new();
    for &(name, type_code, stage) in entries {
        let needle = format!(" = !{{ptr @{name},");
        let id = source
            .lines()
            .find(|line| line.contains(&needle))
            .ok_or("entry metadata missing")?
            .split(" = ")
            .next()
            .ok_or("metadata id missing")?;
        let mut selected = source
            .lines()
            .filter(|line| {
                !["!air.object", "!air.mesh", "!air.fragment"]
                    .iter()
                    .any(|s| line.starts_with(s))
            })
            .collect::<Vec<_>>()
            .join("\n");
        selected.push_str(&format!("\n{stage} = !{{{id}}}\n"));
        let air = metal2vulkan_devtools::llvm_assemble_text(&selected)
            .map_err(|error| format!("fixture assembly: {error:?}"))?;
        functions.push(MtlbFunction {
            name,
            type_code,
            bitcode: wrap(&air),
            constants: vec![],
            public: vec![],
            tags: vec![],
        });
    }
    Ok(functions)
}

fn main() -> Result<(), Box<dyn Error>> {
    let dir = std::env::args_os()
        .nth(1)
        .ok_or("output directory required")?;
    let dir = Path::new(&dir);
    std::fs::create_dir_all(dir)?;
    export(
        &dir.join("triangle.metallib"),
        "reflection/mesh_functions.ll",
        &[
            ("reflection_object", 8, "!air.object"),
            ("reflection_mesh", 7, "!air.mesh"),
            ("reflection_mesh_fragment", 1, "!air.fragment"),
        ],
    )?;
    export(
        &dir.join("grid.metallib"),
        "engine/mesh_barrier.ll",
        &[
            ("mesh_barrier_object", 8, "!air.object"),
            ("mesh_barrier_grid", 7, "!air.mesh"),
            ("mesh_barrier_writer", 7, "!air.mesh"),
            ("mesh_barrier_fragment", 1, "!air.fragment"),
        ],
    )?;
    let public = metal2vulkan_devtools::fixtures_dir();
    let owned =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../metal2vulkan-runtime/tests/fixtures");
    let memory = std::fs::read_to_string(public.join("engine/mesh_object_memory.ll"))?;
    let receiver = std::fs::read_to_string(owned.join("mesh-memory-receiver.ll"))?;
    let mut list = functions(&memory, &[("mesh_object_memory_sums", 8, "!air.object")])?;
    list.extend(functions(
        &receiver,
        &[("mesh_memory_receiver", 7, "!air.mesh")],
    )?);
    std::fs::write(dir.join("memory.metallib"), metallib(&list))?;
    export(
        &dir.join("partial.metallib"),
        "engine/mesh_partial_barrier.ll",
        &[
            ("mesh_partial_barrier_uniform", 8, "!air.object"),
            ("mesh_partial_barrier_early_return", 8, "!air.object"),
            ("mesh_partial_barrier_if", 8, "!air.object"),
            ("mesh_partial_barrier_mesh", 7, "!air.mesh"),
        ],
    )?;
    let counter = std::fs::read_to_string(owned.join("object-grid-counter.ll"))?;
    let empty = std::fs::read_to_string(public.join("engine/mesh_partial_barrier.ll"))?;
    let mut list = functions(&counter, &[("object_grid_counter", 8, "!air.object")])?;
    list.extend(functions(
        &empty,
        &[("mesh_partial_barrier_mesh", 7, "!air.mesh")],
    )?);
    std::fs::write(dir.join("fold.metallib"), metallib(&list))?;
    let quad = std::fs::read_to_string(owned.join("mesh-subgroups.ll"))?;
    let entries = [
        ("object_subgroups", 8, "!air.object"),
        ("mesh_subgroups", 7, "!air.mesh"),
    ];
    std::fs::write(
        dir.join("quad.metallib"),
        metallib(&functions(&quad, &entries)?),
    )?;
    let sum = quad
        .replace(
            "@air.quad_broadcast.u.i32(i32 %tid, i16 0)",
            "@air.simd_sum.u.i32(i32 %tid)",
        )
        .replace(
            "declare i32 @air.quad_broadcast.u.i32(i32, i16) convergent",
            "declare i32 @air.simd_sum.u.i32(i32) convergent",
        );
    std::fs::write(
        dir.join("simd.metallib"),
        metallib(&functions(&sum, &entries)?),
    )?;
    export(
        &dir.join("grids.metallib"),
        "engine/mesh_draws.ll",
        &[
            ("mesh_draws_object", 8, "!air.object"),
            ("mesh_draws_mesh", 7, "!air.mesh"),
            ("mesh_draws_fragment", 1, "!air.fragment"),
        ],
    )?;
    println!("Exported authored mesh fixtures: triangle, grid/writer, memory, partial, fold, quad, simd and grids");
    Ok(())
}
