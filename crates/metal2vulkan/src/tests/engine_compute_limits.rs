//! A compute pipeline descriptor's `maxTotalThreadsPerThreadgroup` beside its kernel's own.
//!
//! The owned fixture `engine/compute_thread_limit` holds a kernel of
//! `[[max_total_threads_per_threadgroup(64)]]` and one without. On every committed profile each
//! descriptor maximum is made or refused as an M3 Max's creation answers it
//! (`compute_pipeline_limits.m`, plain and under API validation alike): one above 1024 is refused for
//! the kernel without a maximum (`ComputePipelineProblem::MaxThreadsOverLimit`), one other than the
//! kernel's own for the other (`MaxThreadsDiffer`, above 1024 too), and the rest are made, the
//! pipeline answering the least of the maxima within the device. So is each required threadgroup
//! size (`requiredThreadsPerThreadgroup`): one of more than 1024 threads is refused
//! (`RequiredOverLimit`), counted without wrapping, as is one with an axis of 0
//! (`RequiredEmptyAxis`) and one above the descriptor's maximum (`RequiredOverMax`). A kernel of
//! `[[required_threads_per_threadgroup(4, 2, 1)]]` (fixture `shader_programs/fixed_threadgroups`)
//! takes no other required size (`RequiredDiffer`), as MSL says. No GPU is used.

use super::engine_mesh::device;
use crate::budget::Budget;
use crate::error::{ComputePipelineProblem as P, DescriptorError, Error};
use crate::library::Library;
use crate::pipeline::descriptor::{ComputePipelineDescriptor, FunctionDescriptor, StageSource};
use crate::pipeline::testing::{engine_dir, engine_fixture, llvm_assemble_text};
use crate::spirv::testing::committed_profiles;

/// Each descriptor maximum of each kernel, and Metal's answer: the state's
/// `maxTotalThreadsPerThreadgroup`, or its creation's error.
const CASES: [(&str, Option<u32>, Result<u32, P>); 11] = [
    ("compute_thread_limit_plain", None, Ok(1024)),
    ("compute_thread_limit_plain", Some(96), Ok(96)),
    ("compute_thread_limit_plain", Some(1024), Ok(1024)),
    (
        "compute_thread_limit_plain",
        Some(1025),
        Err(P::MaxThreadsOverLimit {
            max: 1025,
            limit: 1024,
        }),
    ),
    (
        "compute_thread_limit_plain",
        Some(2048),
        Err(P::MaxThreadsOverLimit {
            max: 2048,
            limit: 1024,
        }),
    ),
    ("compute_thread_limit_64", None, Ok(64)),
    ("compute_thread_limit_64", Some(64), Ok(64)),
    (
        "compute_thread_limit_64",
        Some(32),
        Err(P::MaxThreadsDiffer {
            specified: 64,
            max: 32,
        }),
    ),
    (
        "compute_thread_limit_64",
        Some(128),
        Err(P::MaxThreadsDiffer {
            specified: 64,
            max: 128,
        }),
    ),
    (
        "compute_thread_limit_64",
        Some(2048),
        Err(P::MaxThreadsDiffer {
            specified: 64,
            max: 2048,
        }),
    ),
    ("compute_thread_limit_plain", Some(0), Ok(1024)),
];

/// Every case on every committed profile: a made pipeline answers Metal's maximum
/// (`metal_max_total_threads_per_threadgroup`) and at most it within the device, a refused one
/// Metal's rule.
#[test]
fn a_compute_descriptors_thread_maximum_is_refused_as_metal_refuses_it() {
    let bc = engine_fixture("compute_thread_limit");
    let lib = Library::from_air(&bc).expect("library");
    for (stem, _) in committed_profiles().expect("committed profiles") {
        let dev = device(&stem);
        for (kernel, max, want) in CASES {
            let what = format!("{stem} {kernel} {max:?}");
            let mut d = ComputePipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(lib.function(kernel).expect("function")),
            ));
            d.max_total_threads_per_threadgroup = max;
            let made = dev.compile_compute_pipeline(&d, &Budget::standard());
            match (made, want) {
                (Ok(p), Ok(threads)) => {
                    let info = &p.metal_info;
                    assert_eq!(
                        info.metal_max_total_threads_per_threadgroup, threads,
                        "{what}"
                    );
                    assert!(
                        info.max_total_threads_per_threadgroup <= threads,
                        "{what}: {info:?}"
                    );
                }
                (
                    Err(Error::InvalidDescriptor(DescriptorError::ComputePipeline { problem })),
                    Err(p),
                ) => {
                    assert_eq!(problem, p, "{what}")
                }
                (got, want) => panic!("{what}: {got:?}, Metal {want:?}", got = got.err()),
            }
        }
    }
}

/// A required threadgroup size of up to 1024 threads is made, and one of more is refused, as
/// Metal's descriptor validation ends the process at it (`compute_pipeline_limits.m`,
/// `required-2048`): 2^32 threads, which 32 bits count as none, and 2^64 + 4, which 64 bits count
/// as 4, among them. On every committed profile.
#[test]
fn a_compute_descriptors_required_size_past_metal_s_limit_is_refused() {
    let bc = engine_fixture("compute_thread_limit");
    let lib = Library::from_air(&bc).expect("library");
    let refused = |threads| {
        Some(P::RequiredOverLimit {
            threads,
            limit: 1024,
        })
    };
    let cases = [
        ([8, 8, 1], None),
        ([32, 32, 1], None),
        ([1025, 1, 1], refused(1025)),
        ([2048, 1, 1], refused(2048)),
        ([1 << 16, 1 << 16, 1], refused(1 << 32)),
        ([769_546, 494_770, 48_448_661], refused(u64::MAX)),
    ];
    for (stem, _) in committed_profiles().expect("committed profiles") {
        let dev = device(&stem);
        for (size, want) in cases {
            let mut d =
                ComputePipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(
                    lib.function("compute_thread_limit_plain")
                        .expect("function"),
                )));
            d.required_threads_per_threadgroup = Some(size);
            let got = match dev.compile_compute_pipeline(&d, &Budget::standard()) {
                Ok(_) => None,
                Err(Error::InvalidDescriptor(DescriptorError::ComputePipeline { problem })) => {
                    Some(problem)
                }
                Err(other) => panic!("{stem} {size:?}: {other:?}"),
            };
            assert_eq!(got, want, "{stem} {size:?}");
        }
    }
}

/// A required threadgroup size with an axis of 0, and one of more threads than the descriptor's
/// maximum, are refused, as Metal's descriptor validation ends the process at each
/// (`compute_pipeline_limits.m`, `required-4x0` and `required-64-max-32`); one of the maximum's
/// threads is made, and so is one beside a maximum of 0, which is none. On every committed profile.
#[test]
fn a_compute_descriptors_required_size_of_no_threads_or_past_its_maximum_is_refused() {
    let bc = engine_fixture("compute_thread_limit");
    let lib = Library::from_air(&bc).expect("library");
    let cases = [
        ([8, 4, 1], None, None),
        ([8, 4, 1], Some(32), None),
        ([8, 8, 1], Some(0), None),
        (
            [4, 0, 1],
            None,
            Some(P::RequiredEmptyAxis {
                required: [4, 0, 1],
            }),
        ),
        (
            [64, 1, 1],
            Some(32),
            Some(P::RequiredOverMax {
                threads: 64,
                max: 32,
            }),
        ),
    ];
    for (stem, _) in committed_profiles().expect("committed profiles") {
        let dev = device(&stem);
        for (size, max, want) in cases {
            let what = format!("{stem} {size:?} beside {max:?}");
            let mut d =
                ComputePipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(
                    lib.function("compute_thread_limit_plain")
                        .expect("function"),
                )));
            d.required_threads_per_threadgroup = Some(size);
            d.max_total_threads_per_threadgroup = max;
            let got = match dev.compile_compute_pipeline(&d, &Budget::standard()) {
                Ok(_) => None,
                Err(Error::InvalidDescriptor(DescriptorError::ComputePipeline { problem })) => {
                    Some(problem)
                }
                Err(other) => panic!("{what}: {other:?}"),
            };
            assert_eq!(got, want, "{what}");
        }
    }
}

/// A kernel that states the size of its threadgroups makes a pipeline under a descriptor that
/// requires no size or the same, whose maximum is that size's threads, and none under one that
/// requires another of as many, fewer or more threads. On every committed profile.
#[test]
fn a_kernels_own_required_size_is_the_only_one_its_descriptor_may_require() {
    let path = engine_dir().join("../shader_programs/fixed_threadgroups.ll");
    let text = std::fs::read_to_string(path).expect("the fixture");
    let lib = Library::from_air(&llvm_assemble_text(&text)).expect("library");
    let own = [4, 2, 1];
    let cases = [
        None,
        Some([0; 3]),
        Some(own),
        Some([2, 4, 1]),
        Some([2, 2, 1]),
        Some([8, 2, 1]),
    ];
    for (stem, _) in committed_profiles().expect("committed profiles") {
        let dev = device(&stem);
        for required in cases {
            let function = lib.function("ft_none").expect("function");
            let mut d = ComputePipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(function),
            ));
            d.required_threads_per_threadgroup = required;
            let what = format!("{stem} {required:?}");
            match dev.compile_compute_pipeline(&d, &Budget::standard()) {
                Ok(made) => {
                    let most = made.metal_info.metal_max_total_threads_per_threadgroup;
                    assert_eq!(most, 8, "{what}");
                    assert!(
                        required.is_none_or(|size| size == [0; 3] || size == own),
                        "{what}"
                    );
                }
                Err(Error::InvalidDescriptor(DescriptorError::ComputePipeline { problem })) => {
                    let required = required.expect("a size was required");
                    assert_ne!(required, own, "{what}");
                    let specified = own;
                    assert_eq!(
                        problem,
                        P::RequiredDiffer {
                            specified,
                            required
                        },
                        "{what}"
                    );
                }
                Err(other) => panic!("{what}: {other:?}"),
            }
        }
    }
}

/// A size that is not three whole numbers of at least 1 is refused as the module is read.
#[test]
fn a_kernels_own_required_size_of_another_form_is_refused() {
    let path = engine_dir().join("../shader_programs/fixed_threadgroups.ll");
    let text = std::fs::read_to_string(path).expect("the fixture");
    let stated = "\"work-group-size\"=\"4,2,1\"";
    assert!(text.contains(stated), "the fixture states its size");
    for size in [
        "",
        "4",
        "4,2",
        "4,2,1,1",
        "4,0,1",
        "4,x,1",
        "4,2,-1",
        "4,2,4294967296",
    ] {
        let other = text.replace(stated, &format!("\"work-group-size\"=\"{size}\""));
        let read = Library::from_air(&llvm_assemble_text(&other));
        let error = read.err().unwrap_or_else(|| panic!("{size:?} is taken"));
        let said = error.to_string();
        assert!(
            said.contains("BadValue") && said.contains("work-group-size"),
            "{size:?}: {said}"
        );
    }
}
