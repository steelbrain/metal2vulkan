//! What a device test says where a device lacks what the test needs ([`skipped`]). The test returns
//! there and passes, so that line alone tells a run that tested from one that did not: each leg
//! counts the tests that print one, and names those that did not at its base
//! (`scripts/matrix/results.py`).
//!
//! [`a_device_test_says_why_it_returns`] reads the tests' sources and holds that each `return` from
//! the closure a test hands a device opener says its reason. It reads the shape, not the words: the
//! return's block, or a function its guard or its block calls, says one ([`SAYS`]), or the block
//! holds an assertion, so the test checked what the device answers instead. It does not read a
//! `continue` or an empty loop, nor that the function called says a reason on the path taken.

use std::collections::HashMap;

use crate::tests::crate_dir;

/// Says that the test that runs, or the part of it `why` names, tests nothing on device `name`,
/// for what `why` says the device lacks.
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) fn skipped(name: &str, why: impl std::fmt::Display) {
    println!("SKIPPED: {name}: {why}");
}

/// Says that one form of a test that runs in two (`each_device_in_both_forms`) has nothing to do on
/// device `name`, for `why`. The other form runs the test there, so the test is not a skipped one.
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) fn other_form(name: &str, why: impl std::fmt::Display) {
    println!("OTHER-FORM: {name}: {why}");
}

/// The functions that say a reason: this module's, and the budget tests' for a count not taken.
const SAYS: &[&str] = &["skipped", "other_form", "not_offered"];

/// What a function that says a reason itself holds: its `SKIPPED` line, or the budget tests' word
/// for a count not taken.
const SAID: &[&str] = &["SKIPPED: ", "{NOT_MEASURED}"];

/// Returns whose reason the scan cannot reach: the file, a word of the return's guard, and where the
/// reason is said.
const REACHED: &[(&str, &str)] = &[
    // The scenario is an element of a table; each function of the table says its own.
    ("failed_records.rs", "scenario"),
];

/// A test source: its text, its code ([`code`]) and its blocks, each from its `{` to its `}`.
struct Source {
    file: String,
    text: String,
    code: Vec<u8>,
    blocks: Vec<(usize, usize)>,
}

impl Source {
    fn new(file: &str, text: String) -> Source {
        let code = code(&text);
        let (mut open, mut blocks) = (Vec::new(), Vec::new());
        for (at, &byte) in code.iter().enumerate() {
            match byte {
                b'{' => open.push(at),
                b'}' => blocks.push((open.pop().expect("an opened block"), at)),
                _ => {}
            }
        }
        let file = file.to_owned();
        Source {
            file,
            text,
            code,
            blocks,
        }
    }

    /// The names called in `from..to`, a macro's with its `!`.
    fn calls(&self, from: usize, to: usize) -> impl Iterator<Item = &str> {
        let opens = (from..to).filter(|&at| self.code[at] == b'(');
        opens.filter_map(move |open| {
            let end = open - usize::from(open > from && self.code[open - 1] == b'!');
            let start = (from..end).rev().take_while(|&at| is_word(self.code[at]));
            Some(&self.text[start.last()?..open])
        })
    }

    /// The blocks around `at`, innermost first.
    fn around(&self, at: usize) -> Vec<(usize, usize)> {
        let mut around: Vec<_> = (self.blocks.iter().copied())
            .filter(|&(open, close)| open < at && at < close)
            .collect();
        around.sort_unstable_by(|a, b| b.cmp(a));
        around
    }

    /// Where the statement or the arm that opens the block at `open` starts.
    fn head(&self, open: usize) -> usize {
        let mut depth = 0;
        for at in (0..open).rev() {
            match self.code[at] {
                b')' | b']' => depth += 1,
                b'(' | b'[' if depth == 0 => return at + 1,
                b'(' | b'[' => depth -= 1,
                b';' | b'{' | b'}' if depth == 0 => return at + 1,
                _ => {}
            }
        }
        0
    }

    /// Whether the block at `open` is the body of a closure handed straight to a device opener.
    fn is_device_closure(&self, open: usize) -> bool {
        let before = self.code[..open].trim_ascii_end();
        if before.last() != Some(&b'|') {
            return false;
        }
        let mut depth = 0;
        for at in (0..before.len()).rev() {
            match self.code[at] {
                b')' | b'}' | b']' => depth += 1,
                b'(' if depth == 0 => {
                    let start = (0..at).rev().take_while(|&at| is_word(self.code[at]));
                    let callee = start.last().map_or("", |start| &self.text[start..at]);
                    return callee.contains("each_device") || callee == "each_form";
                }
                b'{' | b'[' | b';' if depth == 0 => return false,
                b'(' | b'{' | b'[' => depth -= 1,
                _ => {}
            }
        }
        false
    }
}

fn is_word(byte: u8) -> bool {
    byte == b'_' || byte.is_ascii_alphanumeric()
}

/// `text` with its comments and its string and character literals blanked, every other byte at its
/// place.
fn code(text: &str) -> Vec<u8> {
    let bytes = text.as_bytes();
    let mut code = bytes.to_vec();
    let mut at = 0;
    while at < bytes.len() {
        let rest = &bytes[at..];
        let after_word = at > 0 && is_word(bytes[at - 1]);
        let blank = match rest[0] {
            b'/' if rest.starts_with(b"//") => {
                rest.iter().position(|&b| b == b'\n').unwrap_or(rest.len())
            }
            b'r' if !after_word => raw_string(rest),
            b'"' => string(rest),
            b'\'' => character(&text[at..]),
            _ => 0,
        };
        code[at..at + blank].fill(b' ');
        at += blank.max(1);
    }
    code
}

/// The length of the string literal `rest` opens with.
fn string(rest: &[u8]) -> usize {
    let mut at = 1;
    while rest[at] != b'"' {
        at += 1 + usize::from(rest[at] == b'\\');
    }
    at + 1
}

/// The length of the raw string literal `rest` opens with; 0 where it opens with none.
fn raw_string(rest: &[u8]) -> usize {
    let hashes = rest[1..].iter().take_while(|&&b| b == b'#').count();
    if rest.get(1 + hashes) != Some(&b'"') {
        return 0;
    }
    let end = format!("\"{}", "#".repeat(hashes));
    let body = &rest[2 + hashes..];
    let length = body.windows(end.len()).position(|w| w == end.as_bytes());
    2 + hashes + length.expect("a closed raw string") + end.len()
}

/// The length of the character literal `rest` opens with; 0 where it opens with a lifetime.
fn character(rest: &str) -> usize {
    let mut chars = rest.char_indices().skip(1);
    match chars.next() {
        Some((_, '\\')) => 4 + rest[3..].find('\'').expect("a closed character"),
        Some(_) => chars
            .next()
            .filter(|&(_, c)| c == '\'')
            .map_or(0, |(at, _)| at + 1),
        None => 0,
    }
}

/// The tests' functions by name: the source each is in, and its body.
type Functions<'s> = HashMap<&'s str, Vec<(&'s Source, usize, usize)>>;

fn functions(sources: &[Source]) -> Functions<'_> {
    let mut functions = Functions::new();
    for source in sources {
        for &(open, close) in &source.blocks {
            let head = source.head(open);
            let text = &source.text[head..open];
            let code = &source.code[head..open];
            let Some(at) = code.windows(3).rposition(|w| w == b"fn ") else {
                continue;
            };
            let name = &text[at + 3..];
            let end = name.bytes().take_while(|&b| is_word(b)).count();
            let named = functions.entry(&name[..end]).or_default();
            named.push((source, open, close));
        }
    }
    functions
}

/// Whether `from..to` of `source` says a reason, itself or in a function it calls, the calls
/// followed `deep` levels. A name the source defines is its own function.
fn says(
    source: &Source,
    (from, to): (usize, usize),
    functions: &Functions<'_>,
    deep: usize,
) -> bool {
    let text = &source.text[from..to];
    SAID.iter().any(|said| text.contains(said))
        || source.calls(from, to).any(|name| {
            if SAYS.contains(&name) {
                return true;
            }
            let Some(named) = functions.get(name).filter(|_| deep > 0) else {
                return false;
            };
            let own = named.iter().any(|(at, ..)| at.file == source.file);
            (named.iter())
                .filter(|(at, ..)| !own || at.file == source.file)
                .any(|&(at, open, close)| says(at, (open, close), functions, deep - 1))
        })
}

/// The returns from a device closure in `sources` that say no reason, and how many there are of
/// them all.
fn silent(sources: &[Source]) -> (Vec<String>, usize) {
    let functions = functions(sources);
    let (mut silent, mut seen) = (Vec::new(), 0);
    for source in sources {
        for (at, _) in source.text.match_indices("return") {
            let after = source.code[at + 6..].trim_ascii_start().first();
            if source.code[at] == b' ' || !matches!(after, Some(b';' | b'}')) {
                continue;
            }
            let around = source.around(at);
            let closure = (around.iter()).find(|(open, _)| {
                let before = source.code[..*open].trim_ascii_end();
                before.last() == Some(&b'|')
            });
            if !closure.is_some_and(|&(open, _)| source.is_device_closure(open)) {
                continue;
            }
            seen += 1;
            let open = around[0].0;
            let head = source.head(open);
            let checks = (source.calls(open, at)).any(|name| {
                name.starts_with("assert") || name == "panic!" || name.starts_with("refus")
            });
            let reached = (REACHED.iter())
                .any(|&(file, word)| source.file == file && source.text[head..open].contains(word));
            if !checks && !reached && !says(source, (head, at), &functions, 5) {
                let line = 1 + source.text[..at].matches('\n').count();
                let guard = source.text[head..open].split_whitespace();
                let guard = guard.collect::<Vec<_>>().join(" ");
                silent.push(format!("{}:{line}: {guard}", source.file));
            }
        }
    }
    (silent, seen)
}

/// Every return from the closure a test hands a device opener says why the device ends the test
/// there, or follows an assertion of its own.
#[test]
fn a_device_test_says_why_it_returns() {
    let dir = crate_dir().join("src").join("tests");
    let mut sources = Vec::new();
    for entry in std::fs::read_dir(&dir).expect("the tests' directory") {
        let path = entry.expect("an entry").path();
        if path.extension().is_some_and(|extension| extension == "rs") {
            let text = std::fs::read_to_string(&path).expect("a source");
            let file = path.file_name().expect("a name").to_string_lossy();
            sources.push(Source::new(&file, text));
        }
    }
    let (silent, seen) = silent(&sources);
    assert!(seen > 0, "no return read in {}", dir.display());
    assert!(
        silent.is_empty(),
        "each returns from a device's closure and says nothing: call `skipped`:\n{}",
        silent.join("\n")
    );
}

/// The scan finds a return that says nothing, whatever else it prints, and passes one that says its
/// reason or checks the device's answer, itself or in a function it calls.
#[test]
fn the_scan_finds_a_silent_return() {
    let test = |body: &str| {
        let helpers = "fn asked(name: &str) -> bool { skipped(name, \"x\"); false }\n\
                       fn quiet() -> [u8; 2] { [0; 2] }\n";
        let text = format!(
            "{helpers}fn a_test() {{ let text = '\"'; \
             each_device(L, |name, _, device| {{ {body} }}); }}"
        );
        silent(&[Source::new("a.rs", text)])
    };
    for (body, found) in [
        ("if x { return; }", 1),
        ("if x { println!(\"{name}: skipped(\"); return; }", 1),
        ("let Some(y) = y else { return };", 1),
        ("let Some(y) = quiet() else { return; };", 1),
        ("if x { skipped(name, \"no such form\"); return; }", 0),
        ("if !asked(name) { return; }", 0),
        ("if x { assert_eq!(a, b); return; }", 0),
    ] {
        let (silent, seen) = test(body);
        assert_eq!((silent.len(), seen), (found, 1), "{body}: {silent:?}");
    }
    // A return from a closure within, such as a hook's, ends no test.
    assert_eq!(test("hook(move || { if x { return; } });").1, 0);
}
