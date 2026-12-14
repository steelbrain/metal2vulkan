//! What a replay prints of the runtime's own work over a case, beside the verdicts: the device's
//! counters across the case, and what the case itself holds of its run. Never compared, against
//! Metal or anything else, and never part of a verdict.
//!
//! Two prints, each scoped so every other case's output stays as it was:
//!
//! - **On every run**, for a case that asks for it ([`Case::diagnostic`]): what the case holds of
//!   its run, a hash of each colour target it names, which the replay reads back after the case
//!   ([`Case::diagnostic_targets`]), the whole [`Metrics`] delta across the case, and the
//!   [`Gauges`] that moved.
//! - **On a divergence**, for a case that diverged: the device's counts since its open, the
//!   visibility counters and the idle frees across the case, the whole delta, and what the case
//!   holds of its run that bears on the divergence ([`Case::diverged`]). The report prints it
//!   only where the known-gaps ledger does not expect the divergence
//!   ([`crate::report::Report::divergences`]).
//!
//! The delta is read from the counters' derived `Debug` text, so a counter the runtime adds is in
//! it with no change here. A leaf whose path names a time (a segment holding `nanos` or `max`, or
//! starting with `longest`) is left out, so two runs' prints differ only where the work did; an
//! array is summed, which turns a histogram of times into its count; and a gauge of thread ids
//! (`threads`) is left out.

use crate::case::{Answer, Case, Side};
use crate::replay::Replayed;
use crate::verdict::Verdict;
use metal2vulkan_runtime::{Gauges, Metrics};
use std::fmt::Debug;
use std::time::Instant;

/// The device's counters and gauges around one case, and when the case ran.
#[derive(Clone, Copy, Debug)]
pub struct Around {
    /// When the device was opened.
    pub opened: Instant,
    /// When the case began, before its side was made.
    pub began: Instant,
    /// When the case ended, after its side was dropped.
    pub ended: Instant,
    /// The counters and gauges as the case began.
    pub before: (Metrics, Gauges),
    /// The counters and gauges as the case ended.
    pub after: (Metrics, Gauges),
}

/// `case`'s colour targets ([`Case::diagnostic_targets`]) as `side` reads them back after the
/// case, a line each: its bytes' SHA-256 and how many of its pixels are white, or why it was not
/// read. Empty for a case that names none.
pub fn colours(case: &dyn Case, side: &mut dyn Side) -> Vec<String> {
    (case.diagnostic_targets().into_iter())
        .map(|(at, target, size)| colour_line(&at, side.read_texture(target, size, 4 * size[0])))
        .collect()
}

/// One colour target as read back, a line.
fn colour_line(at: &str, read: Answer<Vec<u8>>) -> String {
    match read {
        Ok(bytes) => {
            let (pixels, _) = bytes.as_chunks::<4>();
            let white = (pixels.iter())
                .filter(|pixel| pixel.iter().all(|&byte| byte == 0xff))
                .count();
            format!(
                "{at} colour: sha256 {}, {white} of {} pixels white",
                crate::sha256_hex(&bytes),
                pixels.len()
            )
        }
        Err(failure) => format!("{at} colour: not read: {failure:?}"),
    }
}

/// The lines a replay prints on every run of `case`, each naming the case and `device`: what the
/// case holds of its run, `colours` ([`colours`]), the counters that moved across it and the
/// gauges that moved. Empty for a case that asks for no diagnostic.
pub fn every_run(
    case: &dyn Case,
    device: &str,
    around: &Around,
    colours: Vec<String>,
) -> Vec<String> {
    let Some(held) = case.diagnostic(around.opened) else {
        return Vec::new();
    };
    let mut lines = held;
    lines.extend(colours);
    lines.extend(metrics_moved(&around.before.0, &around.after.0));
    lines.extend(gauges_moved(&around.before.1, &around.after.1));
    let name = case.name();
    lines
        .into_iter()
        .map(|line| format!("diagnosis {name} on {device}: {line}"))
        .collect()
}

/// What the replay holds of `case` beyond its transcript, where `row` diverged: `None` for every
/// other verdict.
pub fn divergent(row: &Replayed, case: &dyn Case, around: &Around) -> Option<Vec<String>> {
    if !matches!(row.verdict, Verdict::Divergent { .. }) {
        return None;
    }
    let (before, after) = (&around.before.0, &around.after.0);
    let (gauges_before, gauges_after) = (&around.before.1, &around.after.1);
    let seconds = |from: Instant, to: Instant| to.saturating_duration_since(from).as_secs_f64();
    let (frees_before, frees_after) = (&before.idle_frees_by_cause, &after.idle_frees_by_cause);
    let mut lines = vec![
        format!(
            "the case began {:.3} s after the device opened and ran {:.3} s",
            seconds(around.opened, around.began),
            seconds(around.began, around.ended)
        ),
        format!(
            "since the device opened, as the case ended: {} vkQueueSubmit2 calls, {} submit \
             infos, {} command buffers in commit_to_scheduled, {} in gpu_end_to_handler, {} not \
             retired (gauge command_buffers)",
            after.submissions,
            after.submit_infos,
            after.commit_to_scheduled.iter().sum::<u64>(),
            after.gpu_end_to_handler.iter().sum::<u64>(),
            gauges_after.command_buffers
        ),
        format!(
            "across the case: visibility_queries_split {}, visibility_results_summed {}, \
             rendering_interrupts {}; idle frees passed_over {}, quiet {}, short_of_memory {}, \
             spilled {}, over_bound {}; occlusion pools {} -> {}",
            signed(
                before.visibility_queries_split,
                after.visibility_queries_split
            ),
            signed(
                before.visibility_results_summed,
                after.visibility_results_summed
            ),
            signed(before.rendering_interrupts, after.rendering_interrupts),
            signed(frees_before.passed_over, frees_after.passed_over),
            signed(frees_before.quiet, frees_after.quiet),
            signed(frees_before.short_of_memory, frees_after.short_of_memory),
            signed(frees_before.spilled, frees_after.spilled),
            signed(frees_before.over_bound, frees_after.over_bound),
            gauges_before.occlusion_pools,
            gauges_after.occlusion_pools
        ),
    ];
    lines.extend(metrics_moved(before, after));
    lines.extend(gauges_moved(gauges_before, gauges_after));
    lines.extend(case.diverged(&row.ours, around.opened));
    Some(lines)
}

/// Every counter of `after` that differs from `before`, a line each in the counters' own order:
/// `metrics <path> +<difference>`, times left out.
pub fn metrics_moved(before: &Metrics, after: &Metrics) -> Vec<String> {
    moved(before, after)
        .into_iter()
        .map(|(path, was, is)| format!("metrics {path} {}", signed(was, is)))
        .collect()
}

/// Every gauge of `after` that differs from `before`, a line each in the gauges' own order:
/// `gauge <path> <before> -> <after>`, times and thread ids left out.
pub fn gauges_moved(before: &Gauges, after: &Gauges) -> Vec<String> {
    moved(before, after)
        .into_iter()
        .filter(|(path, _, _)| !path.split('.').any(|segment| segment == "threads"))
        .map(|(path, was, is)| format!("gauge {path} {was} -> {is}"))
        .collect()
}

/// `after` less `before`, with its sign.
fn signed(before: u64, after: u64) -> String {
    match after.checked_sub(before) {
        Some(more) => format!("+{more}"),
        None => format!("-{}", before - after),
    }
}

/// The leaves of two values of one type that differ, as their paths and both numbers.
fn moved<T: Debug>(before: &T, after: &T) -> Vec<(String, u64, u64)> {
    let was = leaves(&format!("{before:?}"));
    let is = leaves(&format!("{after:?}"));
    is.into_iter()
        .filter_map(|(path, now)| {
            let then = (was.iter())
                .find(|(held, _)| *held == path)
                .map_or(0, |(_, then)| *then);
            (then != now).then_some((path, then, now))
        })
        .collect()
}

/// The numbers of a derived `Debug` text by their paths, in the text's order: a struct's fields
/// joined by `.`, an array's elements summed under the array's own path, and every path that
/// names a time ([`timed`]) left out. Anything that is not a number, a struct or an array (a
/// `bool`, a string) holds no leaf.
fn leaves(text: &str) -> Vec<(String, u64)> {
    let mut cursor = Cursor {
        text: text.as_bytes(),
        at: 0,
    };
    let item = cursor.item();
    let mut out = Vec::new();
    flatten("", &item, &mut out);
    out
}

/// Whether a path names a time: a segment that holds `nanos` or `max`, or starts with `longest`.
fn timed(path: &str) -> bool {
    path.split('.').any(|segment| {
        segment.contains("nanos") || segment.contains("max") || segment.starts_with("longest")
    })
}

/// Add `item`'s numbers under `path` to `out`.
fn flatten(path: &str, item: &Item, out: &mut Vec<(String, u64)>) {
    match item {
        Item::Number(number) => {
            if timed(path) {
                return;
            }
            match out.iter_mut().find(|(held, _)| held == path) {
                Some((_, sum)) => *sum = sum.saturating_add(*number),
                None => out.push((path.to_owned(), *number)),
            }
        }
        Item::List(items) => {
            for item in items {
                flatten(path, item, out);
            }
        }
        Item::Fields(fields) => {
            for (name, item) in fields {
                let joined = match path {
                    "" => name.clone(),
                    _ => format!("{path}.{name}"),
                };
                flatten(&joined, item, out);
            }
        }
        Item::Other => {}
    }
}

/// A value of a derived `Debug` text.
enum Item {
    Number(u64),
    List(Vec<Item>),
    Fields(Vec<(String, Item)>),
    Other,
}

/// A reader over a derived `Debug` text. Every step takes at least one byte or stops at the end
/// or at a closing bracket, so a text it does not expect ends the walk instead of looping.
struct Cursor<'a> {
    text: &'a [u8],
    at: usize,
}

impl Cursor<'_> {
    fn peek(&self) -> Option<u8> {
        self.text.get(self.at).copied()
    }

    fn skip_space(&mut self) {
        while self.peek().is_some_and(|byte| byte.is_ascii_whitespace()) {
            self.at += 1;
        }
    }

    /// The run of identifier bytes at the cursor.
    fn word(&mut self) -> String {
        let start = self.at;
        while (self.peek()).is_some_and(|byte| byte.is_ascii_alphanumeric() || byte == b'_') {
            self.at += 1;
        }
        String::from_utf8_lossy(&self.text[start..self.at]).into_owned()
    }

    /// One value: a number, a `[...]` list, a `Name { ... }` struct, or anything else, skipped to
    /// the next `,` or closing bracket at its own depth.
    fn item(&mut self) -> Item {
        self.skip_space();
        match self.peek() {
            Some(b'[') => {
                self.at += 1;
                Item::List(self.until(b']', Self::item))
            }
            Some(byte) if byte.is_ascii_digit() => {
                let word = self.word();
                word.parse().map_or(Item::Other, Item::Number)
            }
            Some(byte) if byte.is_ascii_alphabetic() || byte == b'_' => {
                self.word();
                self.skip_space();
                match self.peek() {
                    Some(b'{') => {
                        self.at += 1;
                        Item::Fields(self.until(b'}', Self::field))
                    }
                    _ => {
                        self.skip_other();
                        Item::Other
                    }
                }
            }
            _ => {
                self.skip_other();
                Item::Other
            }
        }
    }

    /// One `name: value` of a struct.
    fn field(&mut self) -> (String, Item) {
        self.skip_space();
        let name = self.word();
        self.skip_space();
        if self.peek() == Some(b':') {
            self.at += 1;
            (name, self.item())
        } else {
            self.skip_other();
            (name, Item::Other)
        }
    }

    /// The `,`-separated entries up to `close`, which it takes.
    fn until<T>(&mut self, close: u8, entry: fn(&mut Self) -> T) -> Vec<T> {
        let mut found = Vec::new();
        loop {
            self.skip_space();
            match self.peek() {
                None => return found,
                Some(byte) if byte == close => {
                    self.at += 1;
                    return found;
                }
                Some(b',') => self.at += 1,
                Some(_) => {
                    let from = self.at;
                    found.push(entry(self));
                    if self.at == from {
                        self.at += 1;
                    }
                }
            }
        }
    }

    /// Past a value it does not read, to the next `,` or closing bracket at its own depth,
    /// stepping over brackets and strings inside it.
    fn skip_other(&mut self) {
        let mut depth = 0_usize;
        while let Some(byte) = self.peek() {
            match byte {
                b'"' => {
                    self.at += 1;
                    while let Some(inner) = self.peek() {
                        self.at += 1;
                        match inner {
                            b'\\' => self.at += 1,
                            b'"' => break,
                            _ => {}
                        }
                    }
                    continue;
                }
                b'[' | b'{' | b'(' => depth += 1,
                b']' | b'}' | b')' if depth == 0 => return,
                b']' | b'}' | b')' => depth -= 1,
                b',' if depth == 0 => return,
                _ => {}
            }
            self.at += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::case::Venue;
    use crate::known_gaps::{Expectation, Expects};
    use crate::replay::Allowances;
    use crate::report::Report;
    use crate::transcript::{ByteLayout, Element, Node, Observed, Sites};

    /// A struct's derived `Debug` text, as `{:?}` writes it: numbers, an array, a struct, an array
    /// of structs, a `bool`, a string holding brackets and commas, times and a tuple.
    const TEXT: &str = r#"Outer { plain: 7, buckets: [1, 2, 3], one: Inner { count: 4, took_nanos: 99 }, many: [Inner { count: 5, took_nanos: 1 }, Inner { count: 6, took_nanos: 2 }], flag: true, named: "a, \" } ]", longest_bytes: 8, wait_max: 9, tuple: (1, 2), last: 10 }"#;

    /// The same, as `{:#?}` writes it.
    const PRETTY: &str = r#"Outer {
    plain: 7,
    buckets: [
        1,
        2,
        3,
    ],
    one: Inner {
        count: 4,
        took_nanos: 99,
    },
    many: [
        Inner {
            count: 5,
            took_nanos: 1,
        },
        Inner {
            count: 6,
            took_nanos: 2,
        },
    ],
    flag: true,
    named: "a, \" } ]",
    longest_bytes: 8,
    wait_max: 9,
    tuple: (
        1,
        2,
    ),
    last: 10,
}"#;

    /// A derived `Debug` text reads as its numbers by path: fields joined, arrays summed, times,
    /// flags, strings and tuples left out, and nothing after a skipped value lost.
    #[test]
    fn a_debug_text_reads_as_its_numbers_by_path() {
        let expected: Vec<(String, u64)> = [
            ("plain", 7),
            ("buckets", 6),
            ("one.count", 4),
            ("many.count", 11),
            ("last", 10),
        ]
        .into_iter()
        .map(|(path, number)| (path.to_owned(), number))
        .collect();
        assert_eq!(leaves(TEXT), expected);
        assert_eq!(leaves(PRETTY), expected);
    }

    /// The runtime's own counters: a counter that moved prints with its difference, a histogram
    /// of times prints its count, a time prints nothing, and two equal reads print nothing.
    #[test]
    fn the_metrics_delta_prints_what_moved_and_no_time() {
        let before = Metrics::default();
        let mut after = Metrics::default();
        after.submissions = 2;
        after.visibility_queries_split = 1;
        after.gpu_run[0] = 1;
        after.gpu_run[3] = 2;
        after.gpu_run_nanos = 500;
        after.idle_frees_by_cause.quiet = 3;
        let lines = metrics_moved(&before, &after);
        for line in [
            "metrics submissions +2",
            "metrics visibility_queries_split +1",
            "metrics gpu_run +3",
            "metrics idle_frees_by_cause.quiet +3",
        ] {
            assert!(lines.iter().any(|found| found == line), "{line}: {lines:?}");
        }
        assert_eq!(lines.len(), 4, "{lines:?}");
        assert!(metrics_moved(&after, &after).is_empty());
        let mut gauges = Gauges::default();
        gauges.occlusion_pools = 1;
        gauges.threads[0] = 1234;
        gauges.shared_idle_age_nanos = 5;
        assert_eq!(
            gauges_moved(&Gauges::default(), &gauges),
            ["gauge occlusion_pools 0 -> 1"]
        );
    }

    /// A colour target read back prints its bytes' hash and its white pixels; one not read says
    /// why.
    #[test]
    fn a_colour_target_prints_its_hash_and_its_white_pixels() {
        let mut bytes = vec![0xff; 64];
        bytes[0] = 0;
        let line = colour_line("pass-0", Ok(bytes.clone()));
        assert_eq!(
            line,
            format!(
                "pass-0 colour: sha256 {}, 15 of 16 pixels white",
                crate::sha256_hex(&bytes)
            )
        );
        let refused = colour_line(
            "pass-1",
            Err(crate::case::Failure::named(
                "NoContents",
                "a private texture",
            )),
        );
        assert!(
            refused.starts_with("pass-1 colour: not read: "),
            "{refused}"
        );
    }

    fn venue() -> Venue {
        Venue {
            device: "stub".to_owned(),
            driver: "stub".to_owned(),
            api: "1.2".to_owned(),
            lossless_compression: true,
            host: None,
        }
    }

    /// A row of `case` with `verdict`, whose transcript holds `words` at `pass-0/words`.
    fn row(case: &str, verdict: Verdict, words: &[u64]) -> Replayed {
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let length = bytes.len() as u64;
        let mut sites = Sites::new();
        sites.push(Node::branch(
            "pass-0",
            vec![Node::leaf(
                "words",
                Observed::bytes(bytes, ByteLayout::buffer(0, length, Element::U64)),
            )],
        ));
        Replayed {
            case: case.to_owned(),
            venue: venue(),
            verdict,
            allowances: Allowances::default(),
            measured_on: None,
            ours: sites.finish(),
        }
    }

    fn around() -> Around {
        let now = Instant::now();
        let mut after = Metrics::default();
        after.submissions = 3;
        after.visibility_queries_split = 1;
        let mut gauges = Gauges::default();
        gauges.occlusion_pools = 1;
        Around {
            opened: now,
            began: now,
            ended: now,
            before: (Metrics::default(), Gauges::default()),
            after: (after, gauges),
        }
    }

    /// A divergent row renders the block, with the case's own lines; a clean one renders nothing.
    /// The report prints a held block only for a divergence the ledger does not expect.
    #[test]
    fn a_divergent_row_renders_the_block_and_a_clean_one_nothing() {
        const CASE: &str = "visibility-counting-offsets";
        let case = crate::cases::named(CASE).expect("the case");
        let diverged = Verdict::Divergent {
            found: Vec::new(),
            refused: Vec::new(),
        };
        let words = [
            16,
            0,
            16,
            48,
            0,
            16,
            0xaaaa_aaaa_aaaa_aaaa,
            0xaaaa_aaaa_aaaa_aaaa,
        ];
        let lines = divergent(&row(CASE, diverged, &words), case.as_ref(), &around())
            .expect("a divergent row holds a block");
        for line in [
            "across the case: visibility_queries_split +1, visibility_results_summed +0, \
             rendering_interrupts +0; idle frees passed_over +0, quiet +0, short_of_memory +0, \
             spilled +0, over_bound +0; occlusion pools 0 -> 1",
            "metrics submissions +3",
            "gauge occlusion_pools 0 -> 1",
            "pass-0: words not read on this run",
            "offset 16: pass-0 Counting, a covering draw, a covering draw; ours 16 (0x10)",
            "offset 48: never set; ours 12297829382473034410 (0xaaaaaaaaaaaaaaaa)",
        ] {
            assert!(
                lines.iter().any(|found| found == line),
                "{line}: {lines:#?}"
            );
        }
        assert!(divergent(&row(CASE, Verdict::Exact, &words), case.as_ref(), &around()).is_none());
        let mut report = Report::new();
        report.hold(CASE, lines);
        let unlisted = |expects| Expectation::Unlisted {
            case: CASE.to_owned(),
            venue: "stub".to_owned(),
            expects,
            site: "case/pass-0/words".to_owned(),
            answer: "16".to_owned(),
            listed: None,
        };
        let block = report.divergences(&[unlisted(Expects::Divergent)]);
        assert!(
            block.contains(&format!("{CASE} diverged")) && block.contains("  offset 16: "),
            "{block}"
        );
        assert_eq!(report.divergences(&[]), "");
        assert_eq!(report.divergences(&[unlisted(Expects::Refused)]), "");
        assert_eq!(
            Report::new().divergences(&[unlisted(Expects::Divergent)]),
            ""
        );
    }
}
