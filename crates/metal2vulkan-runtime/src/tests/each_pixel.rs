//! `crate::each_pixel`: the coverage mask it declares, in modules of the kinds a fragment function
//! makes, each valid before and after by `spirv-val`: one whose function has no 32-bit integer type
//! and one of each sign, a module with a 16-bit one ahead of it, one that stores its depth alone,
//! one that stores nothing and so has no decoration, one whose first type is an extension's, and
//! those that declare the mask themselves, as an
//! input or an output, which stay as they are.

use crate::each_pixel::each_pixel;
use metal2vulkan_devtools::spirv::spirv_val;

/// The IDs of a module's entry point, its colour, its mask and its acceleration structure; those of
/// its types are from 10 on.
const MAIN: u32 = 1;
const COLOR: u32 = 2;
const MASK: u32 = 3;
const RAYS: u32 = 4;
const BOUND: u32 = 30;

/// What a module's function stores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stores {
    Color,
    /// A colour, in a module whose first type is an acceleration structure's.
    ColorBesideRays,
    Depth,
    Nothing,
}

fn op(words: &mut Vec<u32>, code: u32, operands: &[u32]) {
    words.push((operands.len() as u32 + 1) << 16 | code);
    words.extend(operands);
}

/// A fragment module of SPIR-V 1.5 that stores what `stores` says, with an integer type of each of
/// `ints`, its width and whether it is signed, and the coverage mask declared, and stored or
/// loaded, in the storage class `mask`.
fn module(stores: Stores, ints: &[(u32, bool)], mask: Option<u32>) -> Vec<u32> {
    const INPUT: u32 = 1;
    let mut words = vec![0x0723_0203, 0x0001_0500, 0, BOUND, 0];
    let w = &mut words;
    op(w, 17, &[1]); // OpCapability Shader
    if ints.iter().any(|(width, _)| *width == 16) {
        op(w, 17, &[22]); // OpCapability Int16
    }
    let rays = stores == Stores::ColorBesideRays;
    if rays {
        op(w, 17, &[4472]); // OpCapability RayQueryKHR
        let mut name = b"SPV_KHR_ray_query".to_vec();
        name.resize(20, 0);
        let name: Vec<u32> = (name.as_chunks::<4>().0.iter())
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        op(w, 10, &name); // OpExtension
    }
    op(w, 14, &[0, 1]); // OpMemoryModel Logical GLSL450
    let mut entry = vec![4, MAIN, u32::from_le_bytes(*b"main"), 0];
    entry.extend((stores != Stores::Nothing).then_some(COLOR));
    entry.extend(mask.map(|_| MASK));
    op(w, 15, &entry); // OpEntryPoint Fragment
    op(w, 16, &[MAIN, 7]); // OpExecutionMode OriginUpperLeft
    match stores {
        Stores::Color | Stores::ColorBesideRays => {
            op(w, 71, &[COLOR, 30, 0]); // OpDecorate Location 0
        }
        Stores::Depth => {
            op(w, 16, &[MAIN, 12]); // OpExecutionMode DepthReplacing
            op(w, 71, &[COLOR, 11, 22]); // OpDecorate BuiltIn FragDepth
        }
        Stores::Nothing => {}
    }
    if let Some(class) = mask {
        op(w, 71, &[MASK, 11, 20]); // OpDecorate BuiltIn SampleMask
        if class == INPUT {
            op(w, 71, &[MASK, 14]); // OpDecorate Flat
        }
    }
    if rays {
        op(w, 71, &[RAYS, 34, 0]); // OpDecorate DescriptorSet 0
        op(w, 71, &[RAYS, 33, 0]); // OpDecorate Binding 0
        op(w, 5341, &[26]); // OpTypeAccelerationStructureKHR
        op(w, 32, &[27, 0, 26]); // OpTypePointer UniformConstant
        op(w, 59, &[27, RAYS, 0]); // OpVariable
    }
    op(w, 19, &[10]); // OpTypeVoid
    op(w, 33, &[11, 10]); // OpTypeFunction
    op(w, 22, &[12, 32]); // OpTypeFloat
    op(w, 23, &[13, 12, 4]); // OpTypeVector
    let (of, value) = match stores {
        Stores::Depth => (12, 15),
        _ => (13, 16),
    };
    op(w, 32, &[14, 3, of]); // OpTypePointer Output
    op(w, 43, &[12, 15, 0x3f00_0000]); // OpConstant 0.5
    op(w, 44, &[13, 16, 15, 15, 15, 15]); // OpConstantComposite
    if stores != Stores::Nothing {
        op(w, 59, &[14, COLOR, 3]); // OpVariable Output
    }
    for (at, (width, signed)) in (20..).zip(ints) {
        op(w, 21, &[at, *width, u32::from(*signed)]); // OpTypeInt
    }
    if let Some(class) = mask {
        op(w, 43, &[20, 21, 1]); // OpConstant 1
        op(w, 28, &[22, 20, 21]); // OpTypeArray
        op(w, 32, &[23, class, 22]); // OpTypePointer
        op(w, 59, &[23, MASK, class]); // OpVariable
        op(w, 44, &[22, 24, 21]); // OpConstantComposite
    }
    op(w, 54, &[10, MAIN, 0, 11]); // OpFunction
    op(w, 248, &[17]); // OpLabel
    if stores != Stores::Nothing {
        op(w, 62, &[COLOR, value]); // OpStore
    }
    match mask {
        Some(INPUT) => op(w, 61, &[22, 25, MASK]), // OpLoad
        Some(_) => op(w, 62, &[MASK, 24]),         // OpStore
        None => {}
    }
    op(w, 253, &[]); // OpReturn
    op(w, 56, &[]); // OpFunctionEnd
    words
}

/// The instructions of `words`, each its code and its operands.
fn each(words: &[u32]) -> Vec<(u32, &[u32])> {
    let (mut found, mut at) = (Vec::new(), 5);
    while at < words.len() {
        let end = at + (words[at] >> 16) as usize;
        found.push((words[at] & 0xffff, &words[at + 1..end]));
        at = end;
    }
    found
}

fn valid(what: &str, words: &[u32]) {
    spirv_val(words, "vulkan1.3", &[]).unwrap_or_else(|error| panic!("{what}: {error:?}"));
}

#[test]
fn a_fragment_module_declares_the_coverage_mask_it_does_not_read() {
    let color = [
        &[][..],
        &[(32, false)],
        &[(32, true)],
        &[(16, false)],
        &[(16, false), (32, true)],
    ]
    .map(|ints| (Stores::Color, ints));
    let others: [(Stores, &[(u32, bool)]); 4] = [
        (Stores::ColorBesideRays, &[]),
        (Stores::Depth, &[]),
        (Stores::Nothing, &[]),
        (Stores::Nothing, &[(32, false)]),
    ];
    for (stores, ints) in color.into_iter().chain(others) {
        let what = format!("{stores:?}, {ints:?}");
        let before = module(stores, ints, None);
        valid(&what, &before);
        let after = each_pixel(before.clone());
        valid(&what, &after);
        let (old, new) = (each(&before), each(&after));
        let of = |code: u32| new.iter().filter(move |(op, _)| *op == code);
        let masks: Vec<u32> = (of(71))
            .filter(|(_, operands)| operands[1..] == [11, 20])
            .map(|(_, operands)| operands[0])
            .collect();
        let [mask] = masks[..] else {
            panic!("{what}: {} masks", masks.len());
        };
        // An input of the entry's, and in no instruction of the function.
        let (_, entry) = of(15).next().expect("an entry point");
        assert_eq!(entry.last(), Some(&mask), "{what}: the entry's interface");
        let declared: Vec<_> = (of(59)).filter(|(_, v)| v[1] == mask).collect();
        assert!(
            matches!(declared[..], [(_, [_, _, 1])]),
            "{what}: {declared:?}"
        );
        // One type of an integer of 32 bits, and nothing else changed: each instruction there was
        // stands in its order, the entry's one operand longer.
        let words_of_32 = of(21).filter(|(_, int)| int[1] == 32).count();
        assert_eq!(words_of_32, 1, "{what}: types of a 32-bit integer");
        let mut rest = new.iter();
        for (code, operands) in &old {
            let same = |(op, with): &&(u32, &[u32])| {
                op == code && with[..operands.len().min(with.len())] == **operands
            };
            assert!(rest.any(|other| same(&other)), "{what}: {code} gone");
        }
        let more = if ints.iter().any(|(width, _)| *width == 32) {
            6
        } else {
            7
        };
        assert_eq!(new.len(), old.len() + more, "{what}: instructions");
        assert!(after[3] > BOUND, "{what}: the bound");
    }
}

#[test]
fn a_fragment_module_that_declares_the_coverage_mask_stays_as_it_is() {
    for class in [1, 3] {
        let words = module(Stores::Color, &[(32, false)], Some(class));
        valid(&format!("storage class {class}"), &words);
        assert_eq!(
            each_pixel(words.clone()),
            words,
            "a mask in storage class {class}"
        );
    }
}
