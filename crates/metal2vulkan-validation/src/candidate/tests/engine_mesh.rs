//! The engine mesh candidate on a device: the owned object and mesh fixtures ([`crate::mesh_cases`])
//! admitted, prepared and drawn as a run of the candidate draws them, through the runtime under
//! `VK_LAYER_KHRONOS_validation`, against the words Metal drew for them (the M3 Max and an M4,
//! the Metal executor's own tests holding the oracle to them). `G-linux`'s `m2v_cpu_icd` step runs
//! these on lavapipe, whose `VK_EXT_mesh_shader` has the task, mesh and `multiDrawIndirect`
//! features the runtime's mesh set needs.

use crate::candidate::engine::{prepare_case, run_prepared};
use crate::check::admission::{admit, ExecutionRequest};
use crate::mesh_cases::{self, MeshFixtureCase};
use crate::store::CorpusStore;

/// The corpus root the owned fixtures' rows resolve under.
fn root() -> std::path::PathBuf {
    metal2vulkan_devtools::validation_dir().join("corpus")
}

/// `fixture`'s selected output, drawn on the test device as a run of the candidate draws it: the
/// case admitted for the engine's candidate, prepared, and run through the runtime.
fn drawn(fixture: &MeshFixtureCase) -> Vec<u8> {
    let name = &fixture.case.name;
    let device = crate::gpu::TEST_DEVICE;
    let request = ExecutionRequest::EngineCandidate { device };
    let admitted = admit(&root(), fixture.case.clone(), request)
        .unwrap_or_else(|error| panic!("{name}: admission: {error}"));
    let prepared = prepare_case(device, admitted).unwrap_or_else(|error| panic!("{name}: {error}"));
    let run = run_prepared(&prepared)
        .result
        .unwrap_or_else(|error| panic!("{name}: {error}"));
    assert_eq!(run.environment["executor"], "runtime-mesh", "{name}");
    run.output
}

/// A mesh function without an object function, drawn as `draw_mesh_threadgroups` of 3 by 2
/// threadgroups of 4 threads through its fragment partner ([`mesh_cases::grid`]).
#[test]
fn a_mesh_case_draws_metal_s_grid() {
    let fixture = mesh_cases::grid();
    assert_eq!(drawn(&fixture), fixture.metal);
}

/// An object case through its mesh and fragment partners, its object buffer, its payload and the
/// mesh grids its object threadgroups launch ([`mesh_cases::object`]).
#[test]
fn an_object_case_draws_through_its_mesh_partner() {
    let fixture = mesh_cases::object();
    assert_eq!(drawn(&fixture), fixture.metal);
}

/// A mesh case without rasterization, drawn into the oracle's one-pixel sink: its mesh buffer's
/// device write lands ([`mesh_cases::device_write`]).
#[test]
fn a_mesh_case_without_rasterization_observes_its_device_writes() {
    let fixture = mesh_cases::device_write();
    assert_eq!(drawn(&fixture), fixture.metal);
}

/// A mesh case observed through the generated observer fragment in its fragment partner's place
/// ([`mesh_cases::observed`]).
#[test]
fn a_mesh_case_draws_through_its_generated_observer() {
    let fixture = mesh_cases::observed();
    assert_eq!(drawn(&fixture), fixture.metal);
}

/// An object case observed through its launch: the generated mesh function draws a row for each
/// mesh threadgroup the object function launches, with the grid and the payload
/// ([`mesh_cases::launched`]).
#[test]
fn an_object_case_draws_its_launch_through_the_generated_mesh_function() {
    let fixture = mesh_cases::launched();
    assert_eq!(drawn(&fixture), fixture.metal);
}

/// Each payload-reading mesh function of the owned fixtures under the generated object function of
/// its case's object launch: the payload it writes and the grid it launches, through a fragment
/// partner or a generated observer ([`mesh_cases::payload`] and its siblings; `payload_order` on a
/// GPU only, its mesh function aborting the CPU ICD's compiler).
#[test]
fn a_mesh_case_draws_the_payload_its_generated_object_function_writes() {
    let fixtures = [
        mesh_cases::payload(),
        mesh_cases::payload_barrier(),
        mesh_cases::payload_outputs(),
        #[cfg(m2v_gpu)]
        mesh_cases::payload_order(),
    ];
    for fixture in fixtures {
        assert_eq!(drawn(&fixture), fixture.metal, "{}", fixture.case.name);
    }
}

/// The committed object case whose function declares two `[[threadgroup(n)]]` arguments beside a
/// threadgroup array, drawn with the lengths its case states
/// (`setObjectThreadgroupMemoryLength:atIndex:`): each payload word its launch draws holds a word
/// of each argument and one of the array, as another thread of the threadgroup wrote them. The
/// words are those of the case's observation on an M3 Max.
#[test]
fn an_object_case_draws_with_the_threadgroup_memory_its_encoder_gives_it() {
    let name = "an-object-function-s-threadgroup-memory-takes-the-encoder-s-lengths";
    let case = CorpusStore::new(root())
        .read_all_cases()
        .unwrap()
        .into_iter()
        .find(|case| case.name == name)
        .unwrap_or_else(|| panic!("the committed public case {name}"));
    // Thread `t`'s input word is `5 * t + 2`.
    let word = |t: u32| {
        let (first, x, y) = ((t + 1) & 15, (t + 5) & 15, (t + 9) & 15);
        (6 * first + 2)
            .wrapping_add((3 * (5 * x + 2)) << 8)
            .wrapping_add((y + 7) << 16)
            .wrapping_add((100 + ((t + 3) & 15)) << 24)
    };
    let mut words = vec![1, 1, 1, 0];
    words.extend((0..8).map(word));
    words.resize(8 * 8 * 4, 0);
    let metal = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let fixture = MeshFixtureCase { case, metal };
    assert_eq!(drawn(&fixture), fixture.metal);
}
