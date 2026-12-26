//! No owned fixture makes a thread of Metal's do a long piece of work that its text alone states.
//!
//! The recorder runs a case on a Mac somebody may be using, and a fragment function of a million
//! calls hung that GPU. So this test counts what each function of each fixture's Metal text does
//! once at least: its rounds of loops with constant bounds, and the functions it calls, each with
//! its own. A function past [`MOST`] is either smaller or puts the calls behind a branch no thread
//! takes, which keeps the program's size.
//!
//! # What it cannot see
//!
//! - A loop whose bound a buffer holds: that bound is the case's.
//! - What lies behind a branch on a run-time value, which may be taken.
//! - The threads, vertices and pixels of the work, which are the case's too.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// The most rounds and calls one thread's function may do.
const MOST: u64 = 1 << 16;

/// The functions past [`MOST`], and why each stays.
const LARGE: &[(&str, &str)] = &[];

/// A block of a function's text.
#[derive(Default)]
struct Block {
    calls: Vec<String>,
    next: Vec<String>,
    /// The value the block's conditional branch tests.
    tests: Option<String>,
}

/// A function's text: its blocks by label, the first of them, and what defines each value.
#[derive(Default)]
struct Function {
    entry: String,
    blocks: BTreeMap<String, Block>,
    values: BTreeMap<String, String>,
}

/// The words after each `mark` of `line`, up to a character no name holds.
fn after<'a>(line: &'a str, mark: &str) -> Vec<&'a str> {
    let ends = |c: char| !(c.is_alphanumeric() || "._$-".contains(c));
    let of = |rest: &'a str| rest.split(ends).next().unwrap_or_default();
    line.split(mark).skip(1).map(of).collect()
}

/// The functions a module's text defines.
fn functions(text: &str) -> BTreeMap<String, Function> {
    let mut all = BTreeMap::new();
    let mut open: Option<(String, Function)> = None;
    let mut at = String::new();
    for line in text.lines() {
        let Some((name, mut function)) = open.take() else {
            if line.starts_with("define") {
                let name = after(line, "@").first().map(|name| (*name).to_owned());
                at = "entry".to_owned();
                let mut function = Function::default();
                function.entry.clone_from(&at);
                function.blocks.insert(at.clone(), Block::default());
                open = name.map(|name| (name, function));
            }
            continue;
        };
        if line == "}" {
            all.insert(name, function);
            continue;
        }
        let words = line.trim();
        let label = (words.split_once(':'))
            .filter(|(label, _)| !line.starts_with(' ') && !label.contains(' '))
            .map(|(label, _)| label.to_owned());
        if let Some(label) = label {
            at = label;
            // A first block that names itself is the entry.
            let named = function.blocks.len() == 1 && {
                let first = &function.blocks[&function.entry];
                first.calls.is_empty() && first.next.is_empty() && function.values.is_empty()
            };
            if named {
                function.blocks.clear();
                function.entry.clone_from(&at);
            }
            function.blocks.insert(at.clone(), Block::default());
        } else {
            let block = function.blocks.entry(at.clone()).or_default();
            if let Some((value, defined)) = words.split_once(" = ") {
                (function.values).insert(value.trim_start_matches('%').into(), defined.into());
            }
            if words.contains("call ") {
                (block.calls).extend(after(words, "@").first().map(|name| (*name).to_owned()));
            }
            if words.contains("label %") {
                (block.next).extend(after(words, "label %").into_iter().map(str::to_owned));
                if let Some(tested) = words.strip_prefix("br i1 %") {
                    block.tests = tested.split(',').next().map(str::to_owned);
                }
            }
        }
        open = Some((name, function));
    }
    all
}

/// The integer constant at the end of an operand, such as `i32 5` or `5`.
fn constant(operand: &str) -> Option<i64> {
    operand.trim().rsplit(' ').next()?.parse().ok()
}

impl Function {
    /// The blocks each block is reached through alone, itself among them.
    fn dominators(&self) -> BTreeMap<&str, BTreeSet<&str>> {
        let every: BTreeSet<&str> = self.blocks.keys().map(String::as_str).collect();
        let mut of: BTreeMap<&str, BTreeSet<&str>> =
            every.iter().map(|at| (*at, every.clone())).collect();
        of.insert(&self.entry, BTreeSet::from([self.entry.as_str()]));
        loop {
            let mut moved = false;
            for at in every.iter().filter(|at| **at != self.entry) {
                let before = (self.blocks.iter())
                    .filter(|(_, block)| block.next.iter().any(|next| next == at));
                let mut held = before
                    .map(|(from, _)| of[from.as_str()].clone())
                    .reduce(|a, b| a.intersection(&b).copied().collect())
                    .unwrap_or_default();
                held.insert(at);
                if held != of[at] {
                    of.insert(at, held);
                    moved = true;
                }
            }
            if !moved {
                return of;
            }
        }
    }

    /// The rounds of a loop that a branch on `tested` leaves, where its count starts at a constant,
    /// moves by one and is held against one.
    fn rounds(&self, tested: &str) -> Option<u64> {
        let (counted, bound) = (self.values.get(tested)?)
            .strip_prefix("icmp ")?
            .split_once(", ")?;
        let bound = constant(bound)?;
        let of = |value: &str| self.values.get(value).map(String::as_str);
        let steps = |value: &str| {
            let text = of(value).filter(|text| text.starts_with("add "))?;
            let (from, step) = text.split_once(", ")?;
            Some((from.rsplit('%').next()?.to_owned(), constant(step)?))
        };
        let mut count = counted.rsplit('%').next()?.to_owned();
        if let Some((from, _)) = steps(&count) {
            count = from;
        }
        let phi = of(&count).filter(|text| text.starts_with("phi "))?;
        let ways: Vec<&str> = (phi.split('[').skip(1))
            .filter_map(|way| way.split(',').next())
            .collect();
        let start = ways.iter().find_map(|way| constant(way))?;
        let (_, step) = (ways.iter()).find_map(|way| steps(way.trim().strip_prefix('%')?))?;
        Some(bound.abs_diff(start).div_ceil(step.unsigned_abs().max(1)))
    }

    /// What a call of the function does at least: its rounds and calls, each callee's by `called`.
    fn work(&self, called: &mut dyn FnMut(&str) -> u64) -> u64 {
        let over = self.dominators();
        let dominates = |a: &str, b: &str| over[b].contains(a);
        // Each loop: its header, the blocks that go back to it and all its blocks.
        let mut loops: BTreeMap<&str, (Vec<&str>, BTreeSet<&str>)> = BTreeMap::new();
        for (from, block) in &self.blocks {
            for head in block.next.iter().filter(|head| dominates(head, from)) {
                let (backs, body) = loops.entry(head.as_str()).or_default();
                backs.push(from.as_str());
                body.insert(head.as_str());
                let mut reached = vec![from.as_str()];
                while let Some(at) = reached.pop() {
                    if body.insert(at) {
                        let before = (self.blocks.iter())
                            .filter(|(_, block)| block.next.iter().any(|next| next == at));
                        reached.extend(before.map(|(from, _)| from.as_str()));
                    }
                }
            }
        }
        let ends: Vec<&str> = (self.blocks.iter())
            .filter(|(_, block)| block.next.is_empty())
            .map(|(at, _)| at.as_str())
            .collect();
        let mut all = 0u64;
        for (at, block) in &self.blocks {
            // The loops around the block, each run in full where the block runs in each round.
            let mut times = 1u64;
            let mut inner: Vec<&str> = vec![at];
            let mut around: Vec<_> = (loops.iter())
                .filter(|(_, (_, body))| body.contains(at.as_str()))
                .collect();
            around.sort_by_key(|(_, (_, body))| body.len());
            for (head, (backs, body)) in around {
                let sure = (inner.iter()).all(|at| backs.iter().all(|back| dominates(at, back)));
                let leaves = (self.blocks.iter()).filter(|(from, block)| {
                    body.contains(from.as_str())
                        && block.next.iter().any(|next| !body.contains(next.as_str()))
                });
                let rounds = (leaves)
                    .filter_map(|(_, block)| self.rounds(block.tests.as_deref()?))
                    .min();
                times = match sure {
                    true => times.saturating_mul(rounds.unwrap_or(1)),
                    false => 0,
                };
                inner = vec![head];
            }
            if !inner
                .iter()
                .all(|at| ends.iter().all(|end| dominates(at, end)))
            {
                continue;
            }
            let calls = (block.calls.iter())
                .map(|name| called(name))
                .fold(0u64, u64::saturating_add);
            let own = u64::from(loops.contains_key(at.as_str())).saturating_add(calls);
            all = all.saturating_add(times.saturating_mul(own));
        }
        all
    }
}

/// What each function that no other of its module calls does at least: a thread enters one of them,
/// and the rest count where they are called.
fn works(text: &str) -> BTreeMap<String, u64> {
    fn of(name: &str, all: &BTreeMap<String, Function>, done: &mut BTreeMap<String, u64>) -> u64 {
        if let Some(work) = done.get(name) {
            return work.saturating_add(1);
        }
        let Some(function) = all.get(name) else {
            return 0;
        };
        // A function that reaches itself counts once.
        done.insert(name.to_owned(), 0);
        let work = function.work(&mut |callee| of(callee, all, done));
        done.insert(name.to_owned(), work);
        work.saturating_add(1)
    }
    let all = functions(text);
    let mut done = BTreeMap::new();
    for name in all.keys() {
        of(name, &all, &mut done);
    }
    for (name, function) in &all {
        let called = (function.blocks.values()).flat_map(|block| &block.calls);
        for callee in called.filter(|callee| *callee != name) {
            done.remove(callee);
        }
    }
    done
}

/// The `.air.ll` files under `folder`.
fn texts(folder: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let entries = std::fs::read_dir(folder).unwrap_or_else(|e| panic!("{}: {e}", folder.display()));
    for entry in entries {
        let path = entry.expect("a folder's entry").path();
        if path.is_dir() {
            found.extend(texts(&path));
        } else if path.to_string_lossy().ends_with(".air.ll") {
            found.push(path);
        }
    }
    found
}

#[test]
fn no_fixture_states_long_work_for_one_thread() {
    let public = metal2vulkan_devtools::fixtures_dir();
    let texts = texts(&public);
    assert!(texts.len() > 100, "{} texts", texts.len());
    let mut large = BTreeSet::new();
    let mut most = (0, String::new());
    for path in texts {
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
        let name = path
            .strip_prefix(&public)
            .expect("a fixture")
            .display()
            .to_string();
        for (function, work) in works(&text) {
            let place = format!("{}/{function}", name.trim_end_matches(".air.ll"));
            if work > MOST {
                println!("{place}: {work}");
                large.insert(place);
            } else {
                most = most.max((work, place));
            }
        }
    }
    println!("the most of the others: {} of {}", most.0, most.1);
    let known: BTreeSet<String> = LARGE.iter().map(|(place, _)| (*place).to_owned()).collect();
    assert_eq!(large, known, "a function past {MOST} rounds and calls is made smaller, or puts them behind a branch no thread takes");
}

/// The count, over a text whose loops, calls and branches are known.
#[test]
fn the_count_is_of_what_runs() {
    let text = "\
define void @leaf() {
  ret void
}
define void @looped(i32 %0) {
  br label %2

2:                                                ; preds = %2, %1
  %3 = phi i32 [ 0, %1 ], [ %4, %2 ]
  tail call void @leaf() #1
  tail call void @leaf() #1
  %4 = add nuw nsw i32 %3, 2
  %5 = icmp eq i32 %4, 200
  br i1 %5, label %6, label %2

6:                                                ; preds = %2
  ret void
}
define void @branched(i32 %0) {
  %2 = icmp ugt i32 %0, 1000
  br i1 %2, label %3, label %4

3:                                                ; preds = %1
  tail call void @looped(i32 %0) #1
  br label %4

4:                                                ; preds = %3, %1
  tail call void @looped(i32 %0) #1
  tail call void @unknown(i32 %0) #1
  ret void
}
";
    let works = works(text);
    // One call of a hundred rounds, each of itself and two calls: not the call behind the branch.
    assert_eq!(works, BTreeMap::from([("branched".to_owned(), 301)]));
}
