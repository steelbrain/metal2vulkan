//! Rows that find a texture, a sampler or a pointer at run time: in an array of argument buffers,
//! in a local array or struct, by a choice between an argument buffer's and a bound one, and in
//! the members of two argument buffers merged. Rows whose argument buffer holds them in structs of
//! one member each. Rows of structures that hold them, chosen whole, passed by value, and kept in
//! arrays. And argument buffers a kernel writes.

use crate::allowance::Allowance;
use crate::degradation::Degradation;
use crate::function_facts::ConstantValue;
use crate::replay::{notice_allowance, pixel_sampler_scaling_notice};
use crate::shader_programs::{
    answer, f32s, given, u32s, Buffer, Image, Linked, Row, ShaderPrograms, State, Word,
};
use crate::transcript::Element::{self, F32, U32};
use metal2vulkan::metal::TextureType;
use Image::{Colour, Depth, Square, Written};
use State::{Clamp, Repeat};
use Word::{Address, Plain, Sampler, Texture};

/// Every case of this module.
pub fn all() -> [ShaderPrograms; 37] {
    CASES
}

/// The cases of this module.
const CASES: [ShaderPrograms; 37] = [
    ShaderPrograms {
        name: "shader-argument-buffer-elements",
        rows: elements,
        allowances: argument_samplers,
    },
    ShaderPrograms {
        name: "shader-argument-buffer-wrappers",
        rows: wrappers,
        allowances: argument_samplers,
    },
    ShaderPrograms {
        name: "shader-argument-buffer-locals",
        rows: locals,
        allowances: argument_samplers,
    },
    ShaderPrograms {
        name: "shader-locals-not-optimized",
        rows: || locals_of("unoptimized_locals"),
        allowances: argument_samplers,
    },
    ShaderPrograms {
        name: "shader-structs-not-optimized",
        rows: structs,
        allowances: argument_samplers,
    },
    ShaderPrograms {
        name: "shader-chosen-handles",
        rows: chosen,
        allowances: both_samplers,
    },
    ShaderPrograms {
        name: "shader-merged-handles",
        rows: merged,
        allowances: argument_samplers,
    },
    ShaderPrograms {
        name: "shader-argument-buffer-atomics",
        rows: atomics,
        allowances: Vec::new,
    },
    ShaderPrograms {
        name: "shader-texel-offsets",
        rows: offsets,
        allowances: Vec::new,
    },
    ShaderPrograms {
        name: "structures-of-handles-chosen",
        rows: whole_choices,
        allowances: depth_and_samplers,
    },
    ShaderPrograms {
        name: "handles-passed-by-value-without-optimization",
        rows: by_value,
        allowances: both_samplers,
    },
    ShaderPrograms {
        name: "textures-of-merged-argument-buffers",
        rows: merged_buffers,
        allowances: Vec::new,
    },
    ShaderPrograms {
        name: "arrays-of-structures-of-handles",
        rows: arrays,
        allowances: both_samplers,
    },
    ShaderPrograms {
        name: "argument-buffers-of-bound-handles-written",
        rows: handles_written,
        allowances: both_samplers,
    },
    ShaderPrograms {
        name: "handles-of-two-objects",
        rows: || constants_and_objects("shader_programs/handles_of_two_objects"),
        allowances: both_samplers,
    },
    ShaderPrograms {
        name: "handles-of-two-objects-without-fast-math",
        rows: || constants_and_objects("shader_programs/handles_of_two_objects_without_fast_math"),
        allowances: both_samplers,
    },
    ShaderPrograms {
        name: "handles-of-two-objects-without-optimization",
        rows: || two_objects("shader_programs/handles_of_two_objects_unoptimized"),
        allowances: both_samplers,
    },
    ShaderPrograms {
        name: "structures-of-handles-with-functions",
        rows: || with_functions("shader_programs/handles_with_functions"),
        allowances: both_samplers,
    },
    ShaderPrograms {
        name: "structures-of-handles-with-functions-without-optimization",
        rows: || with_functions("shader_programs/handles_with_functions_unoptimized"),
        allowances: both_samplers,
    },
    ShaderPrograms {
        name: "handles-among-members",
        rows: || among_members("shader_programs/handles_among_members"),
        allowances: depth_and_samplers,
    },
    ShaderPrograms {
        name: "handles-among-members-without-optimization",
        rows: || among_members("shader_programs/handles_among_members_unoptimized"),
        allowances: depth_and_samplers,
    },
    ShaderPrograms {
        name: "sizes-of-an-argument-buffer-s-textures",
        rows: || sizes_of_members("shader_programs/texture_sizes"),
        allowances: Vec::new,
    },
    ShaderPrograms {
        name: "sizes-of-an-argument-buffer-s-textures-without-optimization",
        rows: || sizes_of_members("shader_programs/texture_sizes_unoptimized"),
        allowances: Vec::new,
    },
    ShaderPrograms {
        name: "faces-of-an-argument-buffer-s-cubes",
        rows: || vec![faces_of_cubes("shader_programs/cube_members")],
        allowances: Vec::new,
    },
    ShaderPrograms {
        name: "faces-of-an-argument-buffer-s-cubes-without-optimization",
        rows: || vec![faces_of_cubes("shader_programs/cube_members_unoptimized")],
        allowances: Vec::new,
    },
    ShaderPrograms {
        name: "arrays-of-texture-arrays-in-an-argument-buffer",
        rows: || grids("shader_programs/texture_grids"),
        allowances: argument_samplers,
    },
    ShaderPrograms {
        name: "arrays-of-texture-arrays-in-an-argument-buffer-without-optimization",
        rows: || grids("shader_programs/texture_grids_unoptimized"),
        allowances: argument_samplers,
    },
    ShaderPrograms {
        name: "elements-of-an-argument-buffer-at-a-remainder",
        rows: remainders,
        allowances: Vec::new,
    },
    ShaderPrograms {
        name: "structures-of-three-argument-buffers-kept",
        rows: pages_kept,
        allowances: Vec::new,
    },
    ShaderPrograms {
        name: "one-address-copied-out-of-an-argument-buffer",
        rows: layer_references,
        allowances: Vec::new,
    },
    ShaderPrograms {
        name: "handles-of-untyped-buffers",
        rows: || descriptor_heaps("shader_programs/descriptor_heaps"),
        allowances: argument_samplers,
    },
    ShaderPrograms {
        name: "handles-of-untyped-buffers-without-optimization",
        rows: || descriptor_heaps("shader_programs/descriptor_heaps_unoptimized"),
        allowances: argument_samplers,
    },
    ShaderPrograms {
        name: "textures-read-as-several-types",
        rows: || several_types("shader_programs/texture_kinds"),
        allowances: compared_and_samplers,
    },
    ShaderPrograms {
        name: "textures-read-as-several-types-without-optimization",
        rows: || several_types("shader_programs/texture_kinds_unoptimized"),
        allowances: compared_and_samplers,
    },
    ShaderPrograms {
        name: "handles-passed-to-linked-functions",
        rows: linked_handles,
        allowances: argument_samplers,
    },
    ShaderPrograms {
        name: "addresses-of-argument-buffers-in-thread-memory",
        rows: || copied_scenes("shader_programs/copied_scenes", false),
        allowances: Vec::new,
    },
    ShaderPrograms {
        name: "addresses-of-argument-buffers-in-thread-memory-without-optimization",
        rows: || copied_scenes("shader_programs/copied_scenes_unoptimized", true),
        allowances: Vec::new,
    },
];

/// The notice of a sample through an argument buffer's sampler, whose state is not known where
/// the shader is made: the pixel sampler's scaling, whatever the state is.
fn argument_samplers() -> Vec<Allowance> {
    vec![notice_allowance(
        Degradation::ArgumentPixelSamplerScaling.code(),
    )]
}

/// The same of an argument buffer's sampler and of a bound one.
fn both_samplers() -> Vec<Allowance> {
    let mut notices = argument_samplers();
    notices.push(pixel_sampler_scaling_notice());
    notices
}

/// The same, and that of a `Depth32Float` texture loaded with values, here of 0 to 1, which every
/// device keeps.
fn depth_and_samplers() -> Vec<Allowance> {
    let mut notices = both_samplers();
    notices.push(notice_allowance(Degradation::RestrictedDepthUpload.code()));
    notices
}

/// The same, and that of a comparison, whose texel Vulkan holds in 0 to 1 alone, as each here is.
fn compared_and_samplers() -> Vec<Allowance> {
    let mut notices = depth_and_samplers();
    notices.push(notice_allowance(Degradation::RestrictedDepthRange.code()));
    notices
}

/// One of two or three structures of textures, samplers and pointers, returned by a function whole.
fn whole_choices() -> Vec<Row> {
    const FIXTURE: &str = "shader_programs/chosen_structs";
    const SAMPLED: [&[&str]; 4] = [
        &["chosen_by_a_switch"],
        &["chosen_by_their_width"],
        &["chosen_with_an_array_of_structures"],
        &["chosen_with_an_array_of_textures"],
    ];
    let run = |entries: &'static [&'static str]| Row::new(entries[0], FIXTURE, entries, 8);
    let edges = [(0, Clamp), (1, Repeat)];
    let mut rows: Vec<Row> = (SAMPLED.into_iter())
        .map(|entries| {
            run(entries)
                .buffers([answer(0, 8, F32)])
                .textures([(0, Square), (1, Colour(5))])
                .samplers(edges)
        })
        .collect();
    rows.push(
        run(&["chosen_depths"])
            .buffers([answer(0, 8, F32)])
            .textures([(0, Depth)])
            .samplers(edges),
    );
    rows.push(run(&["chosen_textures_written"]).textures([(0, Written(0)), (1, Written(1))]));
    let table = Buffer::argument([
        Texture(Colour(1)),
        Sampler(Repeat),
        Texture(Colour(2)),
        Sampler(Clamp),
    ]);
    rows.push(
        run(&["chosen_or_a_table_s"])
            .buffers([answer(0, 8, F32), table.at(1, 0)])
            .textures([(0, Square), (1, Colour(5))])
            .samplers(edges),
    );
    let answers = [answer(0, 8, F32), answer(1, 8, F32), given(2, 0..16)];
    rows.push(run(&["chosen_pointers"]).buffers(answers));
    rows
}

/// Structures of textures, samplers and pointers passed by value in a library compiled without
/// optimization, and bindings of program scope read there.
fn by_value() -> Vec<Row> {
    const FIXTURE: &str = "shader_programs/handles_by_value";
    let run = |entries: &'static [&'static str]| {
        Row::new(entries[0], FIXTURE, entries, 8).buffers([answer(0, 8, F32)])
    };
    let material = Buffer::argument([Texture(Colour(1)), Texture(Colour(2)), Sampler(Clamp)]);
    vec![
        run(&["handles_returned_and_passed"]).textures([(0, Square)]),
        run(&["pointers_nested_and_passed"]).buffers([given(1, 3..12)]),
        run(&["handles_chosen_and_passed"])
            .textures([(0, Square), (1, Colour(5))])
            .samplers([(0, Clamp), (1, Repeat)]),
        run(&["handles_of_a_buffer_passed"]).buffers([material.at(1, 0)]),
        run(&["a_table_s_sampler_passed"]).textures([(0, Square)]),
        run(&["bindings_of_program_scope"])
            .textures([(0, Square)])
            .samplers([(0, Clamp)]),
    ]
}

/// A `float` in the last eight bytes of an argument buffer's struct.
fn weight(value: f32) -> Word {
    Plain(u64::from(value.to_bits()))
}

/// Textures read through a reference to one of two argument buffers, and along a list of them.
fn merged_buffers() -> Vec<Row> {
    const FIXTURE: &str = "shader_programs/argument_buffers_merged";
    let run = |entries: &'static [&'static str]| {
        Row::new(entries[0], FIXTURE, entries, 8).buffers([answer(0, 8, F32)])
    };
    let table = |first: u32| {
        Buffer::argument([
            Texture(Colour(first)),
            weight(1.0),
            Texture(Colour(first + 1)),
            weight(2.0),
        ])
    };
    // The scene's near and far tables are the row's buffers 1 and 2, its bound table the third.
    let scene = |entries| {
        let scene = Buffer::argument([Address(1, 0), Address(2, 0), Plain(2)]);
        run(entries).buffers([table(1), table(3), table(5).at(2, 0), scene.at(1, 0)])
    };
    // Each node names the one listed before it, and the last to be read none.
    let node = |next, image, by| Buffer::argument([next, Texture(Colour(image)), weight(by)]);
    vec![
        scene(&["nested_or_bound"]),
        scene(&["either_nested"]),
        scene(&["stepped_along"]),
        run(&["walked_along"]).buffers([
            node(Plain(0), 1, 1.0),
            node(Address(1, 0), 2, 2.0),
            node(Address(2, 0), 0, 1.0).at(1, 0),
        ]),
    ]
}

/// Arrays of structures of textures and samplers, made null, set, sorted, copied and read.
fn arrays() -> Vec<Row> {
    const FIXTURE: &str = "shader_programs/arrays_of_handles";
    const BOUND: [&[&str]; 5] = [
        &["made_then_set"],
        &["pushed_and_popped"],
        &["sorted"],
        &["copied_backwards"],
        &["left_null"],
    ];
    let run = |entries: &'static [&'static str]| {
        Row::new(entries[0], FIXTURE, entries, 8).textures([(0, Square), (1, Colour(5))])
    };
    let bound = |entries| {
        run(entries)
            .buffers([answer(0, 8, F32)])
            .samplers([(0, Clamp), (1, Repeat)])
    };
    let table = [
        Texture(Colour(1)),
        weight(1.0),
        Texture(Colour(2)),
        weight(2.0),
    ];
    let tabled = |entries| bound(entries).buffers([Buffer::argument(table).at(1, 0)]);
    let mut rows: Vec<Row> = BOUND.into_iter().map(bound).collect();
    rows.push(tabled(&["set_in_a_loop"]));
    rows.push(tabled(&["used_and_kept"]));
    rows.push(run(&["read_and_written"]).textures([(2, Written(0))]));
    rows
}

/// Argument buffers one kernel writes, of handles bound to it, and another reads.
fn handles_written() -> Vec<Row> {
    const FIXTURE: &str = "shader_programs/handles_written";
    // What the first kernel writes over names the textures it writes, which makes them resident.
    let written = || {
        let mut words = vec![Plain(0); 24];
        words[..3].copy_from_slice(&[Square, Colour(1), Colour(2)].map(Texture));
        Buffer::argument(words).at(1, 0).scratch()
    };
    let table = || {
        let words = [
            Texture(Colour(1)),
            Sampler(Repeat),
            weight(1.0),
            Texture(Colour(2)),
            Sampler(Clamp),
            weight(2.0),
            Texture(Square),
            Sampler(Repeat),
            weight(4.0),
        ];
        Buffer::argument(words).at(2, 0)
    };
    let run = |entries: &'static [&'static str]| {
        Row::new(entries[0], FIXTURE, entries, 8).buffers([answer(0, 8, F32), written(), table()])
    };
    let values = Buffer::of(f32s((1..17u8).map(f32::from)));
    vec![
        run(&["materials_written", "materials_read"]),
        run(&["materials_written_whole", "materials_read"]),
        run(&["materials_moved", "materials_read"]),
        run(&["draws_written", "draws_read"]).buffers([values.at(3, 0)]),
    ]
}

/// One dispatch of eight threads by the kernels `entries` of `fixture`, one of
/// `handles_of_two_objects`' two.
fn of_objects(fixture: &'static str, entries: &'static [&'static str]) -> Row {
    Row::new(entries[0], fixture, entries, 8)
        .buffers([answer(0, 8, F32)])
        .textures([(0, Square), (1, Colour(5)), (2, Colour(2)), (3, Colour(3))])
        .samplers([(0, Clamp), (1, Repeat)])
}

/// [`two_objects`], and a program-scope sampler or an argument's element, which Metal makes a pipeline
/// of from an optimized library alone.
fn constants_and_objects(fixture: &'static str) -> Vec<Row> {
    let run = |entries| of_objects(fixture, entries);
    let mut rows = vec![
        run(&["a_constant_or_an_element"]),
        run(&["constants_chosen_in_a_loop"]),
    ];
    rows.extend(two_objects(fixture));
    rows
}

/// Textures and samplers chosen between an argument's elements, a program-scope sampler, an argument
/// buffer's member and a local copy, and copied between arrays at places only the run knows, of
/// `fixture`.
fn two_objects(fixture: &'static str) -> Vec<Row> {
    let run = |entries| of_objects(fixture, entries);
    let materials = Buffer::argument([
        Texture(Colour(1)),
        Sampler(Repeat),
        Texture(Square),
        Sampler(Clamp),
    ]);
    let materials = || [materials.clone().at(1, 0)];
    let textures = [1, 4, 6, 7].map(|n| Texture(Colour(n)));
    let table = Buffer::argument([&textures[..], &[Sampler(Clamp), Sampler(Repeat)]].concat());
    let filled = Buffer::argument([Plain(0); 6]).at(2, 0).scratch();
    vec![
        run(&["elements_copied_backwards"]),
        run(&["elements_chosen_in_a_loop"]),
        run(&["constants_of_a_table"]),
        run(&["a_member_or_a_constant"]).buffers(materials()),
        run(&["a_member_or_an_element"]).buffers(materials()),
        run(&["the_wider_of_two"]),
        run(&["an_element_of_either"]).buffers([table.clone().at(1, 0)]),
        run(&["an_element_through_a_reference"]).buffers([table.clone().at(1, 0)]),
        run(&["a_table_filled", "a_table_read"]).buffers([table.at(1, 0), filled]),
    ]
}

/// Structures of a texture and a sampler with functions of their own, of `fixture`: swapped, kept on
/// a stack, pointed at, captured and copied.
fn with_functions(fixture: &'static str) -> Vec<Row> {
    let run = |entries: &'static [&'static str]| {
        Row::new(entries[0], fixture, entries, 8)
            .buffers([answer(0, 8, F32)])
            .textures([(0, Square), (1, Colour(5)), (2, Colour(2)), (3, Colour(3))])
            .samplers([(0, Clamp), (1, Repeat)])
    };
    // Two scenes, their weights the buffer before them.
    let scene = |first: u32, sampler, weights| {
        let mut words: Vec<Word> = (first..first + 8).map(|n| Texture(Colour(n))).collect();
        words.extend([Sampler(sampler), Address(1, weights)]);
        words
    };
    let scenes = || {
        let weights = Buffer::of(f32s((1..17u8).map(f32::from)));
        let scenes = Buffer::argument([scene(0, Repeat, 0), scene(7, Repeat, 32)].concat());
        [weights, scenes.at(1, 0)]
    };
    vec![
        run(&["layers_nested"]),
        run(&["layers_swapped"]),
        run(&["layers_on_a_stack"]),
        run(&["a_layer_pointed_at"]),
        run(&["layers_walked"]),
        run(&["a_layer_captured"]),
        run(&["the_first_that_fits"]),
        run(&["a_scene_copied"]).buffers(scenes()),
        run(&["a_scene_s_or_a_bound_one"]).buffers(scenes()),
        run(&["a_group_s_cells"]).threadgroup_memory(32),
        run(&["a_texture_a_switch_returns"]),
    ]
}

/// Textures and samplers chosen among the members of one argument buffer at places the run decides,
/// kept beside bound ones in thread memory, and chosen again there: each texture's number, or twice it
/// and whether the sampler clamps.
fn among_members(fixture: &'static str) -> Vec<Row> {
    let run = |entries: &'static [&'static str]| {
        let texture = |n| Texture(Colour(n));
        let surface = |map, by, tag| [texture(map), Sampler(by), texture(map + 1), Plain(tag)];
        let mut scene = Vec::new();
        scene.extend(surface(4, Clamp, 1));
        scene.extend(surface(7, Repeat, 2));
        scene.extend(surface(9, Clamp, 3));
        scene.extend(surface(11, Repeat, 4));
        scene.extend([texture(13), texture(14), Sampler(Clamp), Sampler(Repeat)]);
        scene.extend([texture(15), texture(16), Sampler(Clamp), Sampler(Repeat)]);
        scene.push(texture(17));
        for first in [19, 22] {
            let layer = |map| [Plain(5 | 6 << 32), texture(map)];
            scene.extend(layer(first).into_iter().chain(layer(first + 1)));
            scene.push(texture(first + 2));
        }
        scene.push(Address(1, 0));
        let sheet = |map, tag| [texture(map), Plain(tag), texture(map + 1), texture(map + 2)];
        let book: Vec<Word> = sheet(25, 7).into_iter().chain(sheet(28, 8)).collect();
        let lights = vec![texture(18), Sampler(Clamp), Sampler(Repeat)];
        Row::new(entries[0], fixture, entries, 8)
            .buffers([
                answer(0, 8, U32),
                Buffer::argument(book),
                Buffer::argument(scene).at(1, 0),
                given(2, [3, 1, 4, 1, 5, 9, 2, 6]),
                Buffer::argument(lights).at(3, 0),
            ])
            .textures([
                (0, Colour(0)),
                (1, Colour(1)),
                (2, Colour(2)),
                (3, Colour(3)),
            ])
            .samplers([(0, Clamp), (1, Repeat)])
    };
    let kinds = |entries: &'static [&'static str]| {
        let kind = |n| [Texture(Colour(32 + n)), Texture(Written(n))];
        let shelf = |n| {
            let one = kind(n).into_iter().chain([Texture(Depth)]);
            one.chain(kind(n + 1)).chain(kind(n + 2))
        };
        Row::new(entries[0], fixture, entries, 8)
            .buffers([
                answer(0, 8, U32),
                Buffer::argument(shelf(0).chain(shelf(3)).collect::<Vec<Word>>()).at(1, 0),
                given(2, [3, 1, 4, 1, 5, 9, 2, 6]),
            ])
            .textures((0..4).map(|n| (n, Colour(n))))
    };
    vec![
        run(&["one_member_or_another"]),
        run(&["a_sampler_by_the_last_key"]),
        run(&["an_array_of_both"]),
        run(&["structures_never_read"]),
        run(&["a_structure_made_again"]),
        run(&["a_stack_turned_twice"]),
        run(&["a_pair_changed_in_rounds"]),
        run(&["members_of_two"]),
        run(&["a_bound_one_or_a_copy_s"]),
        run(&["a_choice_in_a_choice"]),
        run(&["a_texture_kept"]),
        run(&["a_texture_or_none"]),
        run(&["a_choice_decided"]),
        run(&["a_member_passed_and_kept"]),
        run(&["a_member_written_in_rounds"]),
        run(&["an_array_never_read"]),
        run(&["a_sheet_of_the_book_or_not"]),
        run(&["a_mask_of_the_book_or_a_last"]),
        run(&["a_choice_left_with_one_side"]),
        kinds(&["textures_of_three_kinds"]),
        kinds(&["sizes_of_textures_copied"]),
        kinds(&["a_kind_kept_or_another"]),
    ]
}

/// The sizes of textures of each type a kernel may write, of write access and of read and write, at
/// their first level and their second: asked of an argument buffer's members, and of copies of them.
/// The textures of write access are made for shader writes alone.
fn sizes_of_members(fixture: &'static str) -> Vec<Row> {
    let set = |read, narrow| {
        [
            TextureType::Type1D,
            TextureType::Type1DArray,
            TextureType::Type2D,
            TextureType::Type2DArray,
            TextureType::Type3D,
            TextureType::Cube,
            TextureType::CubeArray,
            TextureType::TextureBuffer,
        ]
        .map(|of| Texture(Image::Sized { of, read, narrow }))
    };
    let run = |entries: &'static [&'static str], read| {
        let sets = [set(read, false), set(read, true)].concat();
        Row::new(entries[0], fixture, entries, 4)
            .buffers([answer(0, 4 * 33, U32), Buffer::argument(sets).at(1, 0)])
    };
    vec![
        run(&["sizes_of_members_written"], false),
        run(&["sizes_of_members_updated"], true),
        run(&["sizes_of_copies_written"], false),
        run(&["sizes_of_copies_updated"], true),
        run(&["levels_of_members_written"], false),
        run(&["levels_of_copies_written"], false),
    ]
}

/// A cube and an array of two of an argument buffer, 8 by 8 texels a face: each texel written, then
/// read and written where it is, then read, by three kernels of one pass.
fn faces_of_cubes(fixture: &'static str) -> Row {
    let cube = |of| {
        let (read, narrow) = (true, true);
        Texture(Image::Sized { of, read, narrow })
    };
    let boxes = [cube(TextureType::Cube), cube(TextureType::CubeArray)];
    let entries = &["faces_written", "faces_changed", "faces_read"];
    Row::new("faces", fixture, entries, 1)
        .buffers([answer(0, 768 + 384, U32), Buffer::argument(boxes).at(1, 0)])
        .over([8, 8, 12], [8, 8, 1])
}

/// An argument buffer whose members are arrays of `array<texture2d, 3>` and `array<sampler, 2>`, and one
/// that points to it: each texture's number, or twice it and whether the sampler clamps.
fn grids(fixture: &'static str) -> Vec<Row> {
    let run = |entries: &'static [&'static str]| {
        let colours = |of: std::ops::Range<u32>| of.map(|n| Texture(Colour(n)));
        let mut walls = vec![Plain(1)];
        walls.extend(colours(0..9));
        walls.extend([Clamp, Repeat, Repeat, Clamp, Clamp, Clamp].map(Sampler));
        walls.extend(colours(9..15));
        walls.extend((0..4).map(|n| Texture(Written(n))));
        Row::new(entries[0], fixture, entries, 8).buffers([
            answer(0, 8, U32),
            Buffer::argument(walls).at(1, 0),
            given(2, [3, 1, 4, 1, 5, 9, 2, 6]),
            Buffer::argument([Plain(1), Address(1, 0)]).at(3, 0),
        ])
    };
    vec![
        run(&["a_texture_of_each"]),
        run(&["a_sampler_of_each"]),
        run(&["one_array_or_another"]),
        run(&["arrays_copied"]),
        run(&["an_array_returned"]),
        run(&["arrays_written"]),
        run(&["arrays_of_another"]),
    ]
}

/// Elements `k % 3` of an array of three textures, behind an array whose elements are as large as it:
/// one's number, one's width, and one written.
fn remainders() -> Vec<Row> {
    let run = |entries: &'static [&'static str], members: Vec<Word>| {
        Row::new(entries[0], "shader_programs/folded_remainders", entries, 8).buffers([
            answer(0, 8, U32),
            Buffer::argument(members).at(1, 0),
            given(2, [3, 1, 4, 1, 5, 9, 2, 6]),
        ])
    };
    let scene = || {
        let items = (0..4).flat_map(|n| [Sampler(Clamp), Texture(Colour(n)), Plain(1)]);
        items.chain((4..7).map(|n| Texture(Colour(n)))).collect()
    };
    let book = || {
        let maps = (0..9).map(|n| Texture(Colour(n)));
        let outs = (0..4).map(|n| Texture(Written(n)));
        maps.chain(outs).chain([Plain(1)]).collect()
    };
    vec![
        run(&["a_texture_after_the_items"], scene()),
        run(&["a_size_after_the_maps"], book()),
        run(&["a_texture_written_after_the_maps"], book()),
    ]
}

/// Structures of handles out of an argument buffer, of another it points to and of bound ones, kept in
/// thread memory by the run and one of them read back: its textures' numbers.
fn pages_kept() -> Vec<Row> {
    let page = |edge, map, tag, last| {
        [
            Sampler(edge),
            Texture(Colour(map)),
            Plain(tag),
            Texture(Colour(last)),
        ]
    };
    let run = |entries: &'static [&'static str]| {
        let far = [Texture(Colour(8))]
            .into_iter()
            .chain(page(Repeat, 9, 2, 10));
        let scene = page(Clamp, 3, 1, 4).into_iter();
        let scene = scene.chain([Texture(Colour(5)), Address(1, 0)]);
        Row::new(entries[0], "shader_programs/pages_kept", entries, 8)
            .buffers([
                answer(0, 8, U32),
                Buffer::argument(far.collect::<Vec<Word>>()),
                Buffer::argument(scene.collect::<Vec<Word>>()).at(1, 0),
                given(2, [3, 1, 4, 1, 5, 9, 2, 6]),
            ])
            .textures([(0, Colour(0)), (1, Colour(1))])
            .samplers([(0, Clamp), (1, Repeat)])
    };
    vec![run(&["a_page_kept"]), run(&["a_page_of_four"])]
}

/// Arrays of one address each, copied out of an argument buffer in device memory: the number and the tag
/// of the layer the address names.
fn layer_references() -> Vec<Row> {
    let run = |entries: &'static [&'static str]| {
        let layers = (0..4).flat_map(|n| [Texture(Colour(n + 1)), Plain(u64::from(n) + 11)]);
        let layer = |n: u64| Address(1, 16 * n);
        let scene = [layer(3), layer(1), layer(0), layer(2), Texture(Colour(6))];
        Row::new(entries[0], "shader_programs/layer_references", entries, 8).buffers([
            answer(0, 8, U32),
            Buffer::argument(layers.collect::<Vec<Word>>()),
            Buffer::argument(scene).at(1, 0),
            given(2, [3, 1, 4, 1, 5, 9, 2, 6]),
        ])
    };
    vec![
        run(&["a_reference_copied"]),
        run(&["a_reference_the_run_chooses"]),
        run(&["one_reference_or_another"]),
    ]
}

/// Visible functions that take, return and hand back textures, samplers and structures of them, two
/// of which hold the same members under two names, called by reference and through a pointer the
/// run chooses.
fn linked_handles() -> Vec<Row> {
    const FIXTURE: &str = "shader_programs/linked_handles";
    let run = |entries: &'static [&'static str], functions, depth| {
        // Each item is a texture, a sampler and its tag: the lone one, three, and the two twins.
        let items = [Clamp, Repeat, Clamp, Repeat, Repeat, Clamp].into_iter();
        let items = (0..).zip(items).flat_map(|(n, edge)| {
            let tag = Plain(u64::from(n) + 11);
            [Texture(Colour(n + 1)), Sampler(edge), tag]
        });
        let maps = (0..4).map(|n| Texture(Colour(n + 9)));
        let scene: Vec<Word> = items.chain(maps).collect();
        Row::new(entries[0], FIXTURE, entries, 8)
            .linking(Linked {
                fixture: FIXTURE,
                functions,
                depth,
            })
            .buffers([
                answer(0, 8, U32),
                Buffer::argument(scene).at(1, 0),
                given(2, [3, 1, 4, 1, 5, 9, 2, 6]),
            ])
    };
    vec![
        run(
            &["linked_handles"],
            &[
                "lh_item",
                "lh_twin",
                "lh_twin_of",
                "lh_picked",
                "lh_picked_twin",
            ],
            2,
        ),
        run(
            &["a_twin_to_a_chosen_function"],
            &["lh_twin", "lh_twin_of"],
            2,
        ),
        run(&["an_item_handed_back"], &["lh_handed", "lh_item"], 1),
        run(
            &["a_texture_through_chosen_functions"],
            &["lh_first", "lh_second"],
            1,
        ),
        run(&["textures_to_a_linked_function"], &["lh_maps"], 1),
    ]
}

/// Handles read out of buffers whose type says nothing of them, at places the run picks: sixteen
/// textures, three samplers and sixteen structures of both, bound, or named by an argument buffer
/// or by a buffer of their addresses; textures written, and written and read; and the sizes of
/// textures of every type.
fn descriptor_heaps(fixture: &'static str) -> Vec<Row> {
    let keys = || given(2, [3, 1, 4, 1, 5, 9, 2, 6]);
    let number = |n: u32| Colour((5 * n + 3) % 16);
    let edge = |n: u32| [Clamp, Repeat, Clamp][n as usize % 3];
    let maps = move || Buffer::argument((0..16).map(|n| Texture(number(n))).collect::<Vec<_>>());
    let edges = move || Buffer::argument([Sampler(edge(0)), Sampler(edge(1)), Sampler(edge(2))]);
    let items = move || {
        let item = |n| {
            [
                Texture(number(15 - n)),
                Sampler(edge(n)),
                Plain(u64::from(n) + 21),
            ]
        };
        Buffer::argument((0..16).flat_map(item).collect::<Vec<_>>())
    };
    let run = |entries: &'static [&'static str]| {
        Row::new(entries[0], fixture, entries, 8).buffers([answer(0, 8, U32), keys()])
    };
    let written = (0..16).map(|n| Texture(Written(n % 4)));
    let updated = [
        Image::FlatLevels,
        Image::Sized {
            of: TextureType::Type2D,
            read: true,
            narrow: false,
        },
    ];
    let shapes = |read| {
        let set = |narrow| {
            [
                TextureType::Type1D,
                TextureType::Type1DArray,
                TextureType::Type2D,
                TextureType::Type2DArray,
                TextureType::Type3D,
                TextureType::Cube,
                TextureType::CubeArray,
                TextureType::TextureBuffer,
            ]
            .map(|of| Texture(Image::Sized { of, read, narrow }))
        };
        Buffer::argument([set(false), set(true)].concat()).at(1, 0)
    };
    let sizes = |entries: &'static [&'static str], read| {
        Row::new(entries[0], fixture, entries, 8).buffers([
            answer(0, 8 * 24, U32),
            keys(),
            shapes(read),
        ])
    };
    let sized = (0..16).map(|n| match n % 3 {
        0 => Texture(Square),
        _ => Texture(Colour(n)),
    });
    vec![
        run(&["a_texture_of_a_heap"]).buffers([maps().at(1, 0)]),
        run(&["a_texture_of_a_constant_heap"]).buffers([maps().at(1, 0)]),
        run(&["a_texture_and_a_sampler_of_two_heaps"]).buffers([maps().at(1, 0), edges().at(3, 0)]),
        run(&["items_of_a_heap"]).buffers([items().at(1, 0)]),
        run(&["a_texture_among_bytes"]).buffers([maps().at(1, 0)]),
        // The row's buffers 2, 3 and 4 are the heaps.
        run(&["heaps_of_an_argument_buffer"]).buffers([
            maps(),
            edges(),
            items(),
            Buffer::argument([Address(2, 0), Address(3, 0), Address(4, 0), Plain(6)]).at(4, 0),
        ]),
        run(&["a_heap_of_heaps"]).buffers([
            maps(),
            Buffer::argument([Address(2, 0), Address(2, 48)]).at(5, 0),
        ]),
        run(&["textures_kept_of_a_heap"]).buffers([maps().at(1, 0)]),
        run(&["texels_written_through_a_heap"])
            .buffers([Buffer::argument(written.collect::<Vec<_>>()).at(1, 0)]),
        run(&["texels_updated_through_a_heap"])
            .buffers([Buffer::argument(updated.map(Texture)).at(1, 0)]),
        run(&["sizes_of_a_heap"]).buffers([Buffer::argument(sized.collect::<Vec<_>>()).at(1, 0)]),
        sizes(&["sizes_of_written_shapes"], false),
        sizes(&["sizes_of_updated_shapes"], true),
    ]
}

/// Elements of an untyped buffer read as the type their kind names: colour textures, depth textures,
/// two slices of integers, an integer texture written and read, and addresses; and the sizes of
/// textures of which some are read alone and some are written alone. And a depth texture
/// at a colour texture's argument, member or element, compared, and at a depth texture's, gathered as
/// a colour texture. And members of an argument buffer that hold another kind of thing than they are
/// declared: a sampler, an address and textures.
fn several_types(fixture: &'static str) -> Vec<Row> {
    // A row binds the buffers its kernel reads alone: Metal's validation stops at any other.
    let bare = |entries: &'static [&'static str]| {
        Row::new(entries[0], fixture, entries, 8).buffers([answer(0, 8, U32)])
    };
    let run = |entries| bare(entries).buffers([given(2, [3, 1, 4, 1, 5, 9, 2, 6])]);
    // The integers are the row's buffer `words`.
    let heap = |row: Row, words| {
        let elements = [
            Texture(Colour(5)),
            Texture(Depth),
            Texture(Image::Stacked),
            Texture(Image::FlatLevels),
            Address(words, 0),
            Texture(Depth),
            Texture(Colour(6)),
            Texture(Image::Stacked),
            Texture(Image::FlatLevels),
            Address(words, 32),
        ];
        row.buffers([
            Buffer::of(u32s(700..716)),
            Buffer::argument(elements).at(1, 0),
        ])
    };
    let kinds =
        |row: Row, words| heap(row, words).buffers([given(3, [0, 1, 2, 3, 4, 1, 0, 2, 3, 4])]);
    let held = [Plain(0), Texture(Depth), Plain(0), Texture(Depth)];
    // Textures read alone (kind 0), or updated atomically (2), and textures written alone, in turn.
    let halves = |entries, kind| {
        let elements = (0..10).map(|n| match (n & 1, kind) {
            (0, 0) => Texture(Colour(n)),
            (0, _) => Texture(Image::Counted),
            _ => Texture(Written(n)),
        });
        run(entries).buffers([
            Buffer::argument(elements.collect::<Vec<_>>()).at(1, 0),
            given(3, (0..10).map(|n| [kind, 3][n & 1])),
        ])
    };
    vec![
        kinds(run(&["kinds_of_a_heap"]), 2),
        kinds(bare(&["kinds_of_fixed_places"]), 1),
        kinds(run(&["a_place_read_before_its_kind"]), 2),
        kinds(run(&["an_address_read_after_a_texture"]), 2),
        kinds(run(&["a_texture_read_after_an_address"]), 2),
        halves(&["sizes_beside_writes"], 0),
        halves(&["sizes_beside_reads"], 0),
        halves(&["sizes_beside_atomics"], 2),
        bare(&["a_colour_argument_compared"]).textures([(0, Depth)]),
        run(&["a_colour_member_compared"]).buffers([Buffer::argument(held).at(1, 0)]),
        heap(run(&["a_colour_element_compared"]), 2),
        bare(&["a_depth_argument_gathered_as_colour"]).textures([(0, Depth)]),
        // The integers are the row's buffer 2.
        run(&["members_that_hold_another_kind"]).buffers([
            Buffer::of(u32s(700..708)),
            Buffer::argument([
                Texture(Colour(5)),
                Sampler(Repeat),
                Address(2, 0),
                Texture(Colour(9)),
                Texture(Colour(6)),
                Texture(Depth),
            ])
            .at(1, 0),
        ]),
    ]
}

/// Two scenes, one naming the other, each of three layers' addresses; copied into thread memory, or
/// kept there as an array of their addresses, and read back at places the run decides: each
/// texture's number. In the last buffer each thread has a scene of its own, in device memory. `layer`
/// adds the kernel that copies a layer through an address of the copy: what an M3 Max reads out of
/// that copy is zeros where Metal's compiler optimizes, and right where it does not.
fn copied_scenes(fixture: &'static str, layer: bool) -> Vec<Row> {
    let run = |entries: &'static [&'static str]| {
        let layers = (0..6).flat_map(|n| {
            [
                Texture(Colour(n)),
                Plain(u64::from(n) + 1),
                Texture(Colour(6 + 2 * n)),
                Texture(Colour(7 + 2 * n)),
            ]
        });
        // The layers are the row's buffer 1, 32 bytes each, and the second scene its buffer 2.
        let scene = |layers: [u32; 3], first, other| {
            let [a, b, c] = layers.map(|n| Address(1, 32 * u64::from(n)));
            [a, b, c, Texture(Colour(first)), other, Plain(7)]
        };
        let own = (0..8).flat_map(|i| {
            let layers = [i % 3, (i + 1) % 3, (i + 2) % 3];
            scene(layers, 18, Address(2, 0))
        });
        Row::new(entries[0], fixture, entries, 8).buffers([
            answer(0, 8, U32),
            Buffer::argument(layers.collect::<Vec<Word>>()),
            Buffer::argument(scene([3, 4, 5], 19, Plain(0))),
            Buffer::argument(scene([0, 1, 2], 18, Address(2, 0))).at(1, 0),
            given(2, [3, 1, 4, 1, 5, 9, 2, 6]),
            Buffer::argument(own.collect::<Vec<Word>>()).at(3, 0),
        ])
    };
    let mut rows = vec![
        run(&["a_layer_of_a_copied_scene"]),
        run(&["a_scene_passed_by_value"]),
        run(&["scenes_copied_in_rounds"]),
        run(&["a_layer_put_into_a_copy"]),
        run(&["a_copied_scene_of_device_memory"]),
        run(&["a_scene_of_an_array"]),
    ];
    if layer {
        rows.insert(3, run(&["a_layer_copied_from_a_copy"]));
    }
    rows
}

/// Two `float`s as eight bytes of an argument buffer.
fn pair(a: f32, b: f32) -> Word {
    Plain(u64::from(a.to_bits()) | u64::from(b.to_bits()) << 32)
}

/// A `float4` a thread, for `threads` threads, compared.
fn vectors(index: u32, threads: usize) -> Buffer {
    answer(index, 4 * threads, F32)
}

/// Textures at a constant element past the first of an array of argument buffers, and at two
/// run-time indices: the argument buffer's and its array's.
fn elements() -> Vec<Row> {
    let tiles = || {
        let tile = |n: u8| {
            let tint = [n + 1, 2 * n, 3, n];
            [
                Texture(Colour(u32::from(n))),
                Plain(u64::from(u32::from_le_bytes(tint))),
            ]
        };
        Buffer::argument([tile(0), tile(1), tile(2)].concat()).at(0, 0)
    };
    const ELEMENTS: &str = "argument_buffer_elements";
    let mut rows = vec![
        Row::new("second-element", ELEMENTS, &["ab_second_element"], 2)
            .buffers([tiles(), vectors(1, 2)]),
        Row::new("second-and-picked", ELEMENTS, &["ab_second_and_picked"], 2)
            .buffers([tiles(), vectors(1, 2)]),
        Row::new("nested-second", ELEMENTS, &["ab_nested_second_element"], 2).buffers([
            Buffer::argument([
                Texture(Colour(3)),
                Sampler(Repeat),
                Texture(Colour(4)),
                Sampler(Clamp),
            ]),
            Buffer::argument([Address(0, 0)]).at(0, 0),
            vectors(1, 2),
        ]),
    ];
    // `Material` of `argument_buffer_indices`: four maps, two masks, a sampler, eight bytes of
    // padding and the tint.
    let material = |maps: [u32; 4], masks: [u32; 2], own, [r, g, b, a]: [f32; 4]| {
        let mut words: Vec<Word> = Vec::new();
        words.extend(maps.iter().chain(&masks).map(|n| Texture(Colour(*n))));
        words.extend([Sampler(own), Plain(0), pair(r, g), pair(b, a)]);
        words
    };
    let materials = || {
        Buffer::argument(
            [
                material([0, 1, 2, 3], [6, 7], Repeat, [1.0, 2.0, 3.0, 4.0]),
                material([4, 5, 6, 7], [1, 2], Clamp, [4.0, 3.0, 2.0, 1.0]),
            ]
            .concat(),
        )
    };
    // Every pair of an argument buffer and an element, `elements` of them.
    let picks = |elements: u32| given(1, (0..8).flat_map(move |i| [i >> 2, (i * 3) % elements]));
    const INDICES: &str = "argument_buffer_indices";
    for (name, entries, elements) in [
        ("two-indices", &["abi_two_indices"], 4),
        ("second-picked", &["abi_second_picked"], 4),
        ("other-picked", &["abi_other_picked"], 2),
    ] {
        rows.push(Row::new(name, INDICES, entries, 8).buffers([
            materials().at(0, 0),
            picks(elements),
            vectors(2, 8),
        ]));
    }
    rows.push(
        Row::new(
            "nested-two-indices",
            INDICES,
            &["abi_nested_two_indices"],
            8,
        )
        .buffers([
            materials(),
            Buffer::argument([Address(0, 0)]).at(0, 0),
            picks(4),
            vectors(2, 8),
        ]),
    );
    rows
}

/// Members that are structs of one thing each: a number, a texture, a sampler, a pointer, an array
/// of such structs, and a struct of two of them.
fn wrappers() -> Vec<Row> {
    let vectors_from =
        |first: u32, count: u32| Buffer::of(f32s((0..4 * count).map(move |i| (first + i) as f32)));
    let whole = |value: f32| Plain(u64::from(value.to_bits()));
    const ENTRIES: [&[&str]; 2] = [&["aw_members"], &["aw_copied"]];
    ENTRIES
        .map(|entries| {
            let arguments = Buffer::argument([
                Address(0, 0),
                // The first vector's index, and the step to the next thread's.
                Plain(2 | 3 << 32),
                Texture(Colour(0)),
                Sampler(Repeat),
                Address(1, 0),
                Texture(Colour(1)),
                Texture(Colour(2)),
                Texture(Colour(3)),
                Texture(Colour(4)),
                whole(2.0),
                whole(0.5),
                Texture(Colour(5)),
            ]);
            Row::new(
                entries[0],
                "shader_programs/argument_buffer_wrappers",
                entries,
                4,
            )
            .buffers([
                vectors_from(1, 12),
                vectors_from(101, 4),
                arguments.at(0, 0),
                vectors(1, 4 * 8),
            ])
        })
        .into()
}

/// An argument buffer's handles kept in a function's own arrays and structs, and read back at a
/// place the run picks.
fn locals_of(fixture: &'static str) -> Vec<Row> {
    of_material(
        fixture,
        &[
            (&["abl_textures"], &[&[0], &[1], &[2]]),
            (&["abl_samplers"], &[&[0], &[1]]),
            (&["abl_struct"], &[&[0], &[3], &[8]]),
            (&["abl_whole"], &[&[0, 0], &[0, 1], &[1, 0], &[1, 1]]),
            (&["abl_beside_bound"], &[&[0], &[1], &[2]]),
            (&["abl_samplers_beside_bound"], &[&[0], &[1], &[2]]),
        ],
    )
}

/// Structs of an argument buffer's textures moved whole: passed, returned and assigned.
fn structs() -> Vec<Row> {
    let picks: &[&[u32]] = &[&[0], &[1]];
    of_material(
        "unoptimized_structs",
        &[(&["abs_passed"], picks), (&["abs_chosen"], picks)],
    )
}

/// The kernels of `fixture` and the numbers each picks with, over an argument buffer of four
/// textures, two samplers and a vector, a bound texture and a bound sampler.
fn of_material(
    fixture: &'static str,
    kernels: &[(&'static [&'static str], &[&[u32]])],
) -> Vec<Row> {
    let material = || {
        Buffer::argument([
            Texture(Colour(0)),
            Texture(Colour(1)),
            Texture(Colour(2)),
            Texture(Colour(3)),
            Sampler(Repeat),
            Sampler(Clamp),
            pair(1.0, 2.0),
            pair(3.0, 4.0),
        ])
        .at(0, 0)
    };
    let mut rows = Vec::new();
    for (entries, picks) in kernels {
        for pick in *picks {
            let name = format!("{}/{pick:?}", entries[0]);
            rows.push(
                Row::new(name.replace(", ", "-"), fixture, entries, 4)
                    .buffers([material(), given(1, pick.iter().copied()), vectors(2, 4)])
                    .textures([(0, Colour(4))])
                    .samplers([(0, Clamp)]),
            );
        }
    }
    rows
}

/// [`locals_of`] the optimized kernels, and handles parked in memory.
fn locals() -> Vec<Row> {
    let mut rows = locals_of("argument_buffer_locals");
    // Handles parked in a struct beside arrays a loop writes. The loop runs `n` passes, which is
    // at least 4, so that it writes each row and weight.
    for (entries, n) in [
        (&["parked_heap_handles"], 5),
        (&["parked_heap_handles_read"], 6),
        (&["parked_heap_handles_copied"], 7),
        (&["parked_heap_handles_stepped"], 5),
    ] {
        rows.push(
            Row::new(entries[0], "parked_heap_handles", entries, 4).buffers([
                Buffer::argument([Sampler(Repeat)]).at(28, 0),
                Buffer::argument([Texture(Colour(5))]).at(29, 0),
                vectors(0, 4),
                given(1, [n]),
            ]),
        );
    }
    rows
}

/// A bound texture or sampler or an argument buffer's, and an element of one of two bound arrays,
/// as run-time data says.
fn chosen() -> Vec<Row> {
    const EITHER: &str = "argument_buffer_or_bound";
    // Three argument buffers of a texture and a sampler.
    let materials = || {
        Buffer::argument([
            Texture(Colour(0)),
            Sampler(Clamp),
            Texture(Colour(1)),
            Sampler(Repeat),
            Texture(Colour(2)),
            Sampler(Clamp),
        ])
        .at(0, 0)
    };
    let mut rows = Vec::new();
    let mut either = |entries: &'static [&'static str], picks: &[&[u32]]| {
        for pick in picks {
            let name = format!("{}/{pick:?}", entries[0]);
            rows.push(
                Row::new(name.replace(", ", "-"), EITHER, entries, 4)
                    .buffers([materials(), given(1, pick.iter().copied()), vectors(2, 4)])
                    .textures([(0, Colour(3)), (1, Colour(4))])
                    .samplers([(0, Repeat)]),
            );
        }
    };
    either(&["aob_texture"], &[&[0], &[1]]);
    either(&["aob_two_textures"], &[&[0, 0], &[0, 1], &[1, 0]]);
    either(&["aob_carried_texture"], &[&[1], &[3]]);
    either(&["aob_sampler"], &[&[0], &[1]]);
    // The argument buffer's side alone: where the kernel picks the sampler its source states
    // (`pick` 0), the M3 Max samples through the argument buffer's all the same.
    either(&["aob_constexpr_sampler"], &[&[1]]);
    either(&["aob_carried_sampler"], &[&[1], &[3]]);
    for pick in [0, 1] {
        rows.push(
            Row::new(
                format!("aob_written_texture/[{pick}]"),
                EITHER,
                &["aob_written_texture"],
                4,
            )
            .buffers([
                Buffer::argument([Texture(Written(0))]).at(0, 0),
                given(1, [pick]),
            ])
            .textures([(0, Written(1))]),
        );
    }
    const ARRAYS: &str = "handle_array_choices";
    for picks in [[0, 2], [1, 2], [1, 3]] {
        rows.push(
            Row::new(
                format!("hac_textures/[{}-{}]", picks[0], picks[1]),
                ARRAYS,
                &["hac_textures"],
                2,
            )
            .buffers([given(0, picks), vectors(1, 2)])
            .textures((0..4).chain(5..8).map(|n| (n, Colour(n)))),
        );
        rows.push(
            Row::new(
                format!("hac_samplers/[{}-{}]", picks[0], picks[1]),
                ARRAYS,
                &["hac_samplers"],
                4,
            )
            .buffers([given(0, picks), vectors(1, 4)])
            .textures([(0, Colour(0))])
            .samplers((0..8).map(|n| (n, [Repeat, Clamp][usize::from(n % 3 == 0)]))),
        );
    }
    for picks in [[1, 3], [3, 3]] {
        rows.push(
            Row::new(
                format!("hac_carried/[{}-{}]", picks[0], picks[1]),
                ARRAYS,
                &["hac_carried"],
                2,
            )
            .buffers([given(0, picks), vectors(1, 2)])
            .textures((0..8).map(|n| (n, Colour(n)))),
        );
    }
    rows
}

/// Members of two argument buffers merged, one of which a function constant can remove; a handle
/// beside plain members of a returned struct; handles and an address read through a buffer that
/// states no layout.
fn merged() -> Vec<Row> {
    const GATED: &str = "gmm_gated_members_merged";
    // Two of `Scene`, each a texture pair, a sampler and the address of its `Detail`.
    let scenes = || {
        [
            Buffer::of(f32s([1.0, 2.0, 3.0, 4.0])),
            Buffer::of(f32s([5.0, 6.0, 7.0, 8.0])),
            Buffer::argument([
                Texture(Colour(0)),
                Texture(Colour(1)),
                Sampler(Clamp),
                Address(0, 0),
            ])
            .at(1, 0),
            Buffer::argument([
                Texture(Colour(2)),
                Texture(Colour(3)),
                Sampler(Repeat),
                Address(1, 0),
            ])
            .at(2, 0),
        ]
    };
    let mut rows = Vec::new();
    let mut gated =
        |entries: &'static [&'static str], has_scene, modes: &[u32], vectors_: usize| {
            for mode in modes {
                let name = format!("{}/{has_scene}/{mode}", entries[0]);
                rows.push(
                    Row::new(name, GATED, entries, 1)
                        .constants([ConstantValue::bool_at(0, has_scene)])
                        .buffers(scenes())
                        .buffers([given(0, [*mode]), vectors(3, vectors_)])
                        .textures([(0, Colour(4))]),
                );
            }
        };
    gated(&["gmm_pointers"], true, &[0, 1, 2, 3], 5);
    gated(&["gmm_textures"], true, &[0, 1, 2, 4, 7], 4);
    gated(&["gmm_samplers"], true, &[0, 1], 1);
    // Without the gated argument, the kernel reads only what the present one holds.
    gated(&["gmm_samplers"], false, &[0], 1);
    const RETURNED: &str = "returned_plain_members";
    for entries in [&["rpm_pair"], &["rpm_weights"]] {
        rows.push(
            Row::new(entries[0], RETURNED, entries, 4)
                .buffers([
                    Buffer::of(f32s([2.0, 3.0, 5.0, 7.0])).at(0, 0),
                    answer(1, 4, F32),
                ])
                .textures([(0, Colour(1))]),
        );
    }
    rows.push(
        Row::new(
            "untyped-buffer",
            "ubt_untyped_buffer_texture",
            &["ubt_cast"],
            1,
        )
        .buffers([
            Buffer::argument([Texture(Colour(6)), Sampler(Clamp)]).at(0, 0),
            vectors(1, 1),
        ]),
    );
    // The pointer lies at byte 6 of the argument, which is bound at byte 2; its byte 0 is 9.
    rows.push(
        Row::new(
            "pointer-in-bytes",
            "byte_buffer_pointers",
            &["byte_buffer_pointer_load"],
            4,
        )
        .buffers([
            Buffer::of(u32s([1000, 2000, 3000, 4000])),
            Buffer::argument([Plain(9 << 16), Address(0, 0)]).at(0, 2),
            answer(1, 4, U32),
        ]),
    );
    rows
}

/// Textures of an argument buffer updated atomically, read back, and asked for their levels.
fn atomics() -> Vec<Row> {
    const HANDLES: &str = "shader_programs/texture_handles";
    let updated = || {
        Buffer::argument([
            Texture(Image::Stacked),
            Texture(Image::StackedSigned),
            Texture(Image::Line),
        ])
        .at(0, 0)
    };
    vec![
        Row::new(
            "least-and-greatest",
            HANDLES,
            &["th_least", "th_read_back"],
            64,
        )
        .buffers([updated(), answer(1, 64, U32)]),
        // The even words are the read before the atomic, which nothing orders before it.
        Row::new("read-again", HANDLES, &["th_read_again"], 32)
            .buffers([updated(), answer(1, 64, U32).except((0..64).step_by(2))]),
        Row::new("levels", HANDLES, &["th_levels"], 1).buffers([
            Buffer::argument([
                Texture(Image::FlatLevels),
                Texture(Image::StackedLevels),
                Texture(Image::DeepLevels),
            ])
            .at(0, 0),
            answer(1, 3, U32),
        ]),
    ]
}

/// Offsets known at run time, of a nearest sampler at pixel coordinates.
fn offsets() -> Vec<Row> {
    let over = |name: &str, [x0, y0, x1, y1]: [i32; 4]| {
        let bytes = [x0, y0, x1, y1].map(i32::to_le_bytes).concat();
        Row::new(name, "shader_programs/texture_handles", &["th_offsets"], 16)
            .buffers([Buffer::of(bytes).at(0, 0), answer(1, 64, Element::F32)])
            .textures([(0, Image::Square)])
    };
    vec![
        over("around", [-1, -1, 2, 1]),
        over("before", [-3, 0, -1, 2]),
        over("past", [1, 2, 4, 4]),
    ]
}
