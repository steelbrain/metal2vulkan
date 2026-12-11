//! The word judge: reach, bounds, and what a word that no reaching note excuses is.

use super::*;
use PrecisionNote as N;

fn writer(notes: &[PrecisionNote]) -> Vec<RecordedNote> {
    notes
        .iter()
        .map(|&note| RecordedNote { note, writer: true })
        .collect()
}

fn words(shape: WordShape, fed_by: &[Family]) -> OutputWords {
    OutputWords::uniform(WordFacts {
        shape,
        fed_by: Families::of(fed_by),
    })
}

fn floats(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn verdict(
    notes: &[PrecisionNote],
    shape: WordShape,
    fed_by: &[Family],
    metal: u32,
    device: u32,
) -> Verdict {
    judge(
        &writer(notes),
        None,
        &words(shape, fed_by),
        &floats(&[metal]),
        &floats(&[device]),
    )
    .verdict()
}

/// `DeviceDenormals` excuses a `float` word only where both answers lie at or below `2^-126`: the
/// flush before rounding (`+0` against `2^-126`) and a kept denormal against a zero match within
/// its bound; a word above the boundary, a denormal of the other sign, and a word of no float
/// lane are mismatches.
#[test]
fn the_denormal_boundary_excuses_only_words_at_or_below_the_smallest_normal() {
    let product = [Family::FloatArithmetic];
    let boundary = |metal, device| {
        verdict(
            &[N::DeviceDenormals],
            WordShape::Float,
            &product,
            metal,
            device,
        )
    };
    // Metal flushed before rounding; the device rounded to the smallest normal.
    assert_eq!(boundary(0x0000_0000, 0x0080_0000), Verdict::Match);
    assert_eq!(boundary(0x8000_0000, 0x8080_0000), Verdict::Match);
    // Metal kept a denormal; the device flushed it to a zero of either sign.
    assert_eq!(boundary(0x0000_1234, 0x8000_0000), Verdict::Match);
    // Two denormals of one sign.
    assert_eq!(boundary(0x0000_0001, 0x007f_ffff), Verdict::Match);
    // Two nonzero denormals of other signs.
    assert_eq!(boundary(0x0000_0001, 0x8000_0001), Verdict::Mismatch);
    // Above the boundary on either side.
    assert_eq!(boundary(0x0080_0001, 0x0000_0000), Verdict::Mismatch);
    assert_eq!(boundary(0x0100_0000, 0x0080_0000), Verdict::Mismatch);
    // An integer word whose bits read as denormals is no float lane.
    assert_eq!(
        verdict(
            &[N::DeviceDenormals],
            WordShape::Opaque,
            &product,
            0x0000_0003,
            0x0000_0005
        ),
        Verdict::Mismatch
    );
    // A `half` lane takes its own boundary, `2^-14`; the other half of the word is exact.
    let halves = WordShape::Halves {
        low: true,
        high: true,
    };
    assert_eq!(
        verdict(
            &[N::DeviceDenormals],
            halves,
            &product,
            0x3c00_0000,
            0x3c00_0400
        ),
        Verdict::Match
    );
    assert_eq!(
        verdict(
            &[N::DeviceDenormals],
            halves,
            &product,
            0x3c00_0000,
            0x3c00_0401
        ),
        Verdict::Mismatch
    );
    // A word the note does not reach: a copy of an input, fed by no operation.
    assert_eq!(
        verdict(
            &[N::DeviceDenormals],
            WordShape::Float,
            &[],
            0x0000_0000,
            0x0080_0000
        ),
        Verdict::Mismatch
    );
}

/// A note with no bound excuses only the words its operations feed: a division's note does not
/// reach a product's word, a sampling note does not reach a word no sample feeds, and a word the
/// scan could not follow is reached by every note. A note of another stage reaches every word.
#[test]
fn an_unbounded_note_reaches_only_the_words_its_operations_feed() {
    let (metal, device) = (0x3f80_0000, 0x3f80_0003);
    let float = WordShape::Float;
    assert_eq!(
        verdict(
            &[N::NativeDivision],
            float,
            &[Family::FloatArithmetic],
            metal,
            device
        ),
        Verdict::Mismatch
    );
    assert_eq!(
        verdict(
            &[N::NativeDivision],
            float,
            &[Family::Division],
            metal,
            device
        ),
        Verdict::Noted
    );
    assert_eq!(
        verdict(&[N::DeviceSampling], WordShape::Opaque, &[], 3, 4),
        Verdict::Mismatch
    );
    assert_eq!(
        verdict(
            &[N::DeviceSampling],
            WordShape::Opaque,
            &[Family::Texture],
            3,
            4
        ),
        Verdict::Noted
    );
    assert_eq!(
        verdict(
            &[N::DeviceSampling],
            WordShape::Opaque,
            &[Family::Unknown],
            3,
            4
        ),
        Verdict::Noted
    );
    let other_stage = [RecordedNote {
        note: N::DeviceSampling,
        writer: false,
    }];
    assert_eq!(
        judge(
            &other_stage,
            None,
            &words(WordShape::Opaque, &[]),
            &floats(&[3]),
            &floats(&[4])
        )
        .verdict(),
        Verdict::Noted
    );
}

/// `SimdgroupAccessOrder` excuses only a word another thread may write.
#[test]
fn the_access_order_note_reaches_only_words_another_thread_may_write() {
    let (metal, device) = (0x3f80_0000, 0x4000_0000);
    let note = [N::SimdgroupAccessOrder];
    assert_eq!(
        verdict(
            &note,
            WordShape::Float,
            &[Family::FloatArithmetic, Family::Dot],
            metal,
            device
        ),
        Verdict::Mismatch
    );
    assert_eq!(
        verdict(
            &note,
            WordShape::Float,
            &[Family::FloatArithmetic, Family::Unordered],
            metal,
            device
        ),
        Verdict::Noted
    );
}

/// `NativeHalfConversion` reaches only a word `half` arithmetic feeds, and there excuses no
/// difference by a bound: a `half` word fed by `float` arithmetic alone, as a `float` result's
/// narrowing by a move would leave it, is a mismatch; the same word fed by a `half` operation, or a
/// `float` word fed by a conversion from `half`, is a noted difference.
#[test]
fn the_half_rounding_note_reaches_only_words_half_arithmetic_feeds() {
    let halves = WordShape::Halves {
        low: true,
        high: true,
    };
    let note = [N::NativeHalfConversion];
    let (metal, device) = (0x3c00_3c00, 0x3c00_3c28);
    assert_eq!(
        verdict(&note, halves, &[Family::FloatArithmetic], metal, device),
        Verdict::Mismatch
    );
    assert_eq!(
        verdict(
            &note,
            halves,
            &[Family::FloatArithmetic, Family::HalfArithmetic],
            metal,
            device
        ),
        Verdict::Noted
    );
    assert_eq!(
        verdict(
            &note,
            WordShape::Float,
            &[Family::HalfArithmetic],
            0x3f80_0000,
            0x3f80_2000
        ),
        Verdict::Noted
    );
}

/// `NativeNanEncoding` excuses a word only where both answers are NaNs of its lane's format.
#[test]
fn a_nan_encoding_excuses_only_two_nans() {
    let fed = [Family::FloatArithmetic];
    let note = [N::NativeNanEncoding];
    assert_eq!(
        verdict(&note, WordShape::Float, &fed, 0x7fc0_0000, 0xffc0_0000),
        Verdict::Match
    );
    assert_eq!(
        verdict(&note, WordShape::Float, &fed, 0x7fc0_0000, 0x7f80_0000),
        Verdict::Mismatch
    );
    assert_eq!(
        verdict(&note, WordShape::Float, &fed, 0x3f80_0000, 0x3f80_0001),
        Verdict::Mismatch
    );
    assert_eq!(
        verdict(&note, WordShape::Opaque, &fed, 0x7fc0_0000, 0xffc0_0000),
        Verdict::Mismatch
    );
    // A `half` moved from its bits, fed by no operation: the device's read may quiet it.
    let halves = WordShape::Halves {
        low: true,
        high: true,
    };
    assert_eq!(
        verdict(&note, halves, &[], 0x3c00_7e01, 0x3c00_7e00),
        Verdict::Match
    );
    assert_eq!(
        verdict(&note, halves, &[], 0x3c00_7e01, 0x3c00_7c00),
        Verdict::Mismatch
    );
}

/// `HalfTexelConversion` excuses a `half` one ulp apart, or the largest finite `half` against the
/// infinity of its sign, and nothing further.
#[test]
fn a_half_texel_conversion_excuses_one_half_ulp() {
    let fed = [Family::Texture];
    let note = [N::HalfTexelConversion];
    let halves = WordShape::Halves {
        low: true,
        high: true,
    };
    assert_eq!(
        verdict(&note, halves, &fed, 0x3c00_3c00, 0x3c01_3bff),
        Verdict::Match
    );
    assert_eq!(
        verdict(&note, halves, &fed, 0x0000_7bff, 0x0000_7c00),
        Verdict::Match
    );
    assert_eq!(
        verdict(&note, halves, &fed, 0x0000_fbff, 0x0000_7c00),
        Verdict::Mismatch
    );
    assert_eq!(
        verdict(&note, halves, &fed, 0x3c00_0000, 0x3c02_0000),
        Verdict::Mismatch
    );
}

/// A bounded note's excuse is a match, and wins over a note with no bound; the judgement counts
/// each word once, by the note that excused it.
#[test]
fn a_judgement_counts_each_word_by_its_excuse() {
    let notes = writer(&[N::DeviceDenormals, N::NativeTranscendentals]);
    let output = words(WordShape::Float, &[Family::Function]);
    let golden = floats(&[0x3f80_0000, 0x0000_0000, 0x3f80_0000, 0x3f80_0000]);
    let candidate = floats(&[0x3f80_0000, 0x0080_0000, 0x3f80_0009, 0x3f80_0000]);
    let judgement = judge(&notes, None, &output, &golden, &candidate);
    assert_eq!(judgement.exact, 2);
    assert_eq!(judgement.bounded, [(N::DeviceDenormals, 1)].into());
    assert_eq!(judgement.noted, [(N::NativeTranscendentals, 1)].into());
    assert_eq!(judgement.unexcused, 0);
    assert_eq!(judgement.verdict(), Verdict::Noted);
    // Only the bounded word differs: a match within the bound.
    let candidate = floats(&[0x3f80_0000, 0x0080_0000, 0x3f80_0000, 0x3f80_0000]);
    assert_eq!(
        judge(&notes, None, &output, &golden, &candidate).verdict(),
        Verdict::Match
    );
    // Lengths that differ are a mismatch.
    assert_eq!(
        judge(&notes, None, &output, &golden, &candidate[..4]).verdict(),
        Verdict::Mismatch
    );
}

/// Words past those any thread writes are reached by no note.
#[test]
fn words_no_thread_writes_are_reached_by_no_note() {
    let output = OutputWords {
        words: vec![WordFacts::unknown(WordShape::Float)],
        written_words: Some(1),
    };
    let notes = writer(&[N::DeviceArithmetic]);
    let golden = floats(&[0x3f80_0000, 0x3f80_0000]);
    let first = floats(&[0x3f80_0001, 0x3f80_0000]);
    let second = floats(&[0x3f80_0000, 0x3f80_0001]);
    assert_eq!(
        judge(&notes, None, &output, &golden, &first).verdict(),
        Verdict::Noted
    );
    assert_eq!(
        judge(&notes, None, &output, &golden, &second).verdict(),
        Verdict::Mismatch
    );
}

/// Every precision note has its reach.
#[test]
fn reach_rows_follow_the_notes_operations() {
    assert_eq!(
        reach(N::NativeFma),
        Reach::Families(Families::of(&[Family::Fma]))
    );
    assert_eq!(
        reach(N::SimdgroupAccessOrder),
        Reach::Families(Families::of(&[Family::Unordered]))
    );
    assert_eq!(
        reach(N::NativeHalfConversion),
        Reach::Families(Families::of(&[Family::HalfArithmetic]))
    );
    assert_eq!(reach(N::DeviceLineRasterization), Reach::Every);
    assert_eq!(reach(N::NativeNanEncoding), Reach::Every);
    let families = Families::of(&[Family::Texture, Family::Unknown]);
    let json = serde_json::to_string(&families).unwrap();
    assert_eq!(json, r#"["texture","unknown"]"#);
    assert_eq!(serde_json::from_str::<Families>(&json).unwrap(), families);
}

/// A lane table bounds only the float lanes of its own format that a word holds: a `half` one ulp
/// apart matches under `F16FmaDoubleRounding`; the same bits in a word of no float lane, and a
/// `float` one ulp apart, are mismatches; a trailing partial word takes its low half.
#[test]
fn a_lane_table_bounds_only_its_own_float_lanes() {
    let note = [N::F16FmaDoubleRounding];
    let fed = [Family::Fma];
    let halves = WordShape::Halves {
        low: true,
        high: true,
    };
    assert_eq!(
        verdict(&note, halves, &fed, 0x4000_3c00, 0x4000_3c01),
        Verdict::Match
    );
    assert_eq!(
        verdict(&note, WordShape::Opaque, &fed, 0x4000_3c00, 0x4000_3c01),
        Verdict::Mismatch
    );
    let integer_high = WordShape::Halves {
        low: true,
        high: false,
    };
    assert_eq!(
        verdict(&note, integer_high, &fed, 0x4000_3c00, 0x4001_3c00),
        Verdict::Mismatch
    );
    assert_eq!(
        verdict(&note, WordShape::Float, &fed, 0x3f80_0000, 0x3f80_0001),
        Verdict::Mismatch
    );
    let output = words(halves, &fed);
    let notes = writer(&note);
    assert_eq!(
        judge(&notes, None, &output, &[0x00, 0x3c], &[0x01, 0x3c]).verdict(),
        Verdict::Match
    );
    assert_eq!(
        judge(
            &notes,
            None,
            &output,
            &[0x00, 0x3c, 0x00],
            &[0x01, 0x3c, 0x00]
        )
        .verdict(),
        Verdict::Mismatch
    );
}

/// `DeviceInterpolation` and `QuadsSplitByClipping` are only recorded: a word a varying or a group
/// operation feeds that differs is a mismatch for review.
#[test]
fn a_recorded_note_excuses_no_word_it_reaches() {
    let (metal, device) = (0x3f80_0000, 0x3f80_0001);
    assert_eq!(
        verdict(
            &[N::DeviceInterpolation],
            WordShape::Float,
            &[Family::StageInput],
            metal,
            device
        ),
        Verdict::Mismatch
    );
    assert_eq!(
        verdict(
            &[N::QuadsSplitByClipping],
            WordShape::Opaque,
            &[Family::Group],
            3,
            4
        ),
        Verdict::Mismatch
    );
}

/// A recorded note keeps a word it reaches a mismatch for review where a note with no bound reaches
/// the word too: a colour a `half` conversion feeds, read and written in one draw, differs by far
/// more than a `half` rounds (Metal's -2.0 against the device's -2.5). `NativeHalfConversion` reaches
/// it and `UnorderedFetchWithinDraw` reaches every word, so the word stays unexcused and is counted on
/// the fetch-order note, as the answer gap reads it. Without that note the word is a noted
/// difference. A bounded note within its bound still makes a word a match beside a recorded note.
#[test]
fn a_recorded_note_keeps_a_word_a_note_with_no_bound_reaches_unexcused() {
    let output = words(
        WordShape::Float,
        &[Family::FloatArithmetic, Family::HalfArithmetic],
    );
    let notes = writer(&[N::NativeHalfConversion, N::UnorderedFetchWithinDraw]);
    let (metal, device) = (floats(&[0xc000_0000]), floats(&[0xc020_0000]));
    let judgement = judge(&notes, None, &output, &metal, &device);
    assert_eq!(judgement.verdict(), Verdict::Mismatch);
    assert_eq!(judgement.unexcused, 1);
    assert!(judgement.noted.is_empty());
    assert_eq!(
        judgement.recorded,
        BTreeMap::from([(N::UnorderedFetchWithinDraw, 1)])
    );
    assert_eq!(
        judge(&notes[..1], None, &output, &metal, &device).verdict(),
        Verdict::Noted
    );
    // `DeviceNanEncoding` is only recorded, but its NaNs are judged value by value: it keeps no
    // word for review, and the word stays noted beside it.
    assert_eq!(
        judge(
            &writer(&[N::NativeHalfConversion, N::DeviceNanEncoding]),
            None,
            &output,
            &metal,
            &device
        )
        .verdict(),
        Verdict::Noted
    );
    // A kept denormal against Metal's flush is within `DeviceDenormals`' bound.
    assert_eq!(
        verdict(
            &[N::DeviceDenormals, N::UnorderedFetchWithinDraw],
            WordShape::Float,
            &[Family::FloatArithmetic],
            0,
            1
        ),
        Verdict::Match
    );
}

/// For each only-recorded note, the judgement counts the unexcused words it reaches, once per
/// word whatever module recorded it: a note of the writing module only the words its operations
/// feed, a note of another module and a word the scan could not follow every one. A word equal to
/// Metal's, and a bounded note that excuses nothing, are not counted.
#[test]
fn the_judgement_counts_the_unexcused_words_each_recorded_note_reaches() {
    let shape = |fed_by: &[Family]| WordFacts {
        shape: WordShape::Opaque,
        fed_by: Families::of(fed_by),
    };
    let output = OutputWords {
        words: vec![
            shape(&[Family::Group]),
            shape(&[Family::FloatArithmetic]),
            shape(&[Family::Unknown]),
            shape(&[Family::Group]),
        ],
        written_words: None,
    };
    let notes = [
        RecordedNote {
            note: N::FragmentSimdgroupGrouping,
            writer: true,
        },
        RecordedNote {
            note: N::FragmentSimdgroupGrouping,
            writer: false,
        },
        RecordedNote {
            note: N::UnorderedFetchWithinDraw,
            writer: true,
        },
        RecordedNote {
            note: N::DeviceDenormals,
            writer: true,
        },
    ];
    let metal = floats(&[1, 2, 3, 4]);
    // The last word equals Metal's.
    let device = floats(&[5, 6, 7, 4]);
    let judgement = judge(&notes, None, &output, &metal, &device);
    assert_eq!(judgement.unexcused, 3);
    assert_eq!(judgement.verdict(), Verdict::Mismatch);
    // The note another module recorded reaches every word.
    assert_eq!(
        judgement.recorded,
        BTreeMap::from([
            (N::FragmentSimdgroupGrouping, 3),
            (N::UnorderedFetchWithinDraw, 3)
        ])
    );
    let only_writer = judge(&notes[..1], None, &output, &metal, &device);
    assert_eq!(
        only_writer.recorded,
        BTreeMap::from([(N::FragmentSimdgroupGrouping, 2)])
    );
}
