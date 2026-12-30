//! A fragment function's module for the driver of the row [`DriverBug::UnblendedBetweenBlends`],
//! which shades a draw 2x2 pixels at a time where its function takes nothing that varies between
//! fragments, and may lose what such a draw stored.
//!
//! Mesa's Radeon driver leaves the rate alone for a module that declares the coverage mask
//! `SampleMask` as an input or an output (`force_disable_vrs`, by `sample_mask_in_declared`,
//! `radv_shader_info.c`), so [`each_pixel`] declares that input, which nothing reads. A
//! declaration alone changes nothing the module computes, tests or stores and costs no instruction:
//! the driver asks the rasterizer for the inputs a shader reads. An input that is read in the
//! source and not in the driver's own code, as a position a sum drops, would not do: the driver
//! judges the rest by the code it compiled.
//!
//! [`DriverBug::UnblendedBetweenBlends`]: crate::floor::DriverBug::UnblendedBetweenBlends

const HEADER: usize = 5;
/// The word of the header that is above every ID.
const BOUND: usize = 3;
const ENTRY_POINT: u32 = 15;
/// `OpTypeVoid`, the first, to `OpTypeForwardPointer`, the last without an extension.
const TYPES: std::ops::RangeInclusive<u32> = 19..=39;
const TYPE_INT: u32 = 21;
const TYPE_ARRAY: u32 = 28;
const TYPE_POINTER: u32 = 32;
const CONSTANT: u32 = 43;
const FUNCTION: u32 = 54;
const VARIABLE: u32 = 59;
const DECORATE: u32 = 71;
const INPUT: u32 = 1;
const BUILT_IN: u32 = 11;
const FLAT: u32 = 14;
const SAMPLE_MASK: u32 = 20;

/// `words`, a fragment entry's module as the translator makes it, with the coverage mask declared
/// as an input of its entry: as they are where it declares that already, as an input or an output.
pub(crate) fn each_pixel(words: Vec<u32>) -> Vec<u32> {
    let (mut entry, mut place, mut functions, mut int) = (None, None, None, None);
    let mut at = HEADER;
    while let Some(&first) = words.get(at) {
        let (op, end) = (first & 0xffff, at + (first >> 16).max(1) as usize);
        match (op, words.get(at + 1..end)) {
            (ENTRY_POINT, _) => entry = entry.or(Some((at, end))),
            (DECORATE, Some([_, BUILT_IN, SAMPLE_MASK])) => return words,
            (DECORATE, _) => place = place.or(Some(at)),
            (FUNCTION, _) => {
                functions = Some(at);
                break;
            }
            (op, operands) if TYPES.contains(&op) => {
                place = place.or(Some(at));
                if let (TYPE_INT, Some([id, 32, _])) = (op, operands) {
                    int = Some(*id);
                }
            }
            _ => {}
        }
        at = end;
    }
    // The two decorations go ahead of the first there is. A function that stores nothing and reads
    // nothing leaves a module none, and there they go ahead of its first type, which stands behind
    // where decorations do; a type of an extension's, an acceleration structure's, is a binding's
    // and so has one.
    let (Some((entry, listed)), Some(place), Some(functions)) = (entry, place, functions) else {
        debug_assert!(false, "no entry point, no type or no function");
        return words;
    };
    let bound = words[BOUND];
    let [mask, array, pointer, one, own_int] = std::array::from_fn(|n| bound + n as u32);
    let word = int.unwrap_or(own_int);
    let mut declared = Vec::with_capacity(20);
    if int.is_none() {
        declared.extend([4 << 16 | TYPE_INT, word, 32, 0]);
    }
    declared.extend([4 << 16 | CONSTANT, word, one, 1]);
    declared.extend([4 << 16 | TYPE_ARRAY, array, word, one]);
    declared.extend([4 << 16 | TYPE_POINTER, pointer, INPUT, array]);
    declared.extend([4 << 16 | VARIABLE, pointer, mask, INPUT]);
    let mut made = Vec::with_capacity(words.len() + 28);
    made.extend(&words[..listed]);
    made[BOUND] = bound + 5;
    made[entry] += 1 << 16;
    made.push(mask);
    made.extend(&words[listed..place]);
    made.extend([4 << 16 | DECORATE, mask, BUILT_IN, SAMPLE_MASK]);
    made.extend([3 << 16 | DECORATE, mask, FLAT]);
    made.extend(&words[place..functions]);
    made.extend(declared);
    made.extend(&words[functions..]);
    made
}
