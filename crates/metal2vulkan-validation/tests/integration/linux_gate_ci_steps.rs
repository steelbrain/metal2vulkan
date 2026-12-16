//! The local gate runs every Linux step of `.github/workflows/ci.yml`, by its name, in its order,
//! with ci.yml's own commands. `scripts/linux-gate` runs the steps that execute on no device in its
//! container (`scripts/linux-gate-ci`), then the steps that execute on a device, the steps whose
//! commands call `scripts/lavapipe-image/lavapipe-image`, on its host in the lavapipe image, where
//! CI runs them (`scripts/linux-gate-ci-device`): the container's own Mesa is not the one the
//! conformance ledger's llvmpipe rows hold on. A Linux step of ci.yml that the gate lacks, runs in
//! the other place, runs out of order, or runs with a command other than ci.yml's, fails here.
//!
//! What is held, from what ci.yml's steps look like:
//!
//! - A step that `uses:` an action (the checkout, the caches, cargo-nextest's install) is the
//!   runner's, not a command; the gate's image builds cargo-nextest itself.
//! - A step whose commands install the runner's tools (`rustup toolchain install`, `apt-get
//!   install`) is the image's: `scripts/linux-gate.Dockerfile` installs the toolchain
//!   `rust-toolchain.toml` names with its components, and every package ci.yml's `apt-get install`
//!   names. The gate's container runs offline, so it can install nothing itself.
//! - Every other step is a step of the gate by its name. Its commands are its simple commands, as
//!   written, quotes kept, but for the shell's own plumbing ([`PLUMBING`], keywords, and scalar
//!   assignments such as `out=$RUNNER_TEMP/cpu-icd`, whose places differ between a runner and the
//!   gate): ci.yml's commands and the gate step's are the same list, word for word, less the words
//!   the gate adds ([`gate_words`]): its build share (`-j "$jobs"`, `--build-jobs "$jobs"`), the
//!   crate directory of a binary built in the container's copy of the checkout (`--env
//!   CARGO_MANIFEST_DIR=...`), and a build's messages written to a file
//!   (`--message-format json-render-diagnostics > FILE`). A device step's builds and listings run
//!   in the container instead, before the device steps: each of its commands is the gate step's
//!   next one, or else a command of the container's own steps (the steps ci.yml does not name), in
//!   order across the device steps.
//! - Each `cargo` command runs with ci.yml's environment for it (the job's `env:`, what an earlier
//!   step writes to `$GITHUB_ENV`, the step's `env:` and the `export`s before it), but for
//!   `CARGO_TARGET_DIR`: the gate's targets are on its volume.

use std::collections::BTreeMap;
use std::fs;

/// The command every device step of ci.yml runs.
const IMAGE: &str = "scripts/lavapipe-image/lavapipe-image";

/// The commands that are the shell's plumbing, not a step's work: messages, the shell's options,
/// directories and temporary files, and a function's or a script's end. Their arguments name
/// places, which differ between a runner and the gate.
const PLUMBING: &[&str] = &[
    "echo", "set", "local", "mkdir", "exit", "return", "true", "[", "cat", "rm", "cp", "shopt",
    "test",
];

/// Shell keywords that open a simple command without being its program.
const KEYWORDS: &[&str] = &[
    "if", "then", "else", "elif", "fi", "do", "done", "while", "until", "!", "{", "}",
];

/// Logical lines of the shell text `text`: comment lines dropped, lines continued with a trailing
/// backslash joined, and here-documents' bodies left out.
fn logical_lines(text: &str) -> Vec<String> {
    let mut lines = Vec::new();
    let mut current = String::new();
    let mut heredoc: Option<String> = None;
    for line in text.lines() {
        if let Some(end) = &heredoc {
            if line.trim() == end {
                heredoc = None;
            }
            continue;
        }
        if current.is_empty() && line.trim_start().starts_with('#') {
            continue;
        }
        match line.strip_suffix('\\') {
            Some(head) => {
                current.push_str(head);
                current.push(' ');
            }
            None => {
                current.push_str(line);
                if let Some((_, tail)) = current.split_once("<<") {
                    let end = tail.trim_start_matches('-').split_whitespace().next();
                    heredoc = end.map(|end| end.trim_matches(['\'', '"']).to_string());
                }
                lines.push(current.clone());
                current.clear();
            }
        }
    }
    if !current.is_empty() {
        lines.push(current);
    }
    lines
}

/// The simple commands of the logical line `line`, each its words as written (quotes kept): split
/// at unquoted `;`, `&&`, `||`, `|`, `&`, `(` and `)`, with a redirection's `&` (`2>&1`) kept in
/// its word, an array assignment (`shim=(...)`) kept whole, and an unquoted `#` at a word's start
/// ending the line.
fn simple_commands(line: &str) -> Vec<Vec<String>> {
    let chars: Vec<char> = line.chars().collect();
    let mut commands = Vec::new();
    let mut words: Vec<String> = Vec::new();
    let mut word = String::new();
    let mut quote: Option<char> = None;
    let end_word = |word: &mut String, words: &mut Vec<String>| {
        if !word.is_empty() {
            words.push(word.clone());
            word.clear();
        }
    };
    let end_command = |words: &mut Vec<String>, commands: &mut Vec<Vec<String>>| {
        if !words.is_empty() {
            commands.push(words.clone());
            words.clear();
        }
    };
    let mut at = 0;
    while at < chars.len() {
        let c = chars[at];
        if let Some(open) = quote {
            word.push(c);
            if c == '\\' && open == '"' && at + 1 < chars.len() {
                word.push(chars[at + 1]);
                at += 1;
            } else if c == open {
                quote = None;
            }
            at += 1;
            continue;
        }
        match c {
            '\'' | '"' => {
                quote = Some(c);
                word.push(c);
            }
            '\\' => {
                word.push(c);
                if let Some(&next) = chars.get(at + 1) {
                    word.push(next);
                    at += 1;
                }
            }
            '#' if word.is_empty() => break,
            ' ' | '\t' => end_word(&mut word, &mut words),
            '&' if word.ends_with(['>', '<']) || chars.get(at + 1) == Some(&'>') => word.push(c),
            ';' | '|' | '&' | ')' => {
                if matches!(c, '|' | '&') && chars.get(at + 1) == Some(&c) {
                    at += 1;
                }
                end_word(&mut word, &mut words);
                end_command(&mut words, &mut commands);
            }
            '(' if word.ends_with('=') && assignment(&word) => {
                // An array assignment: its elements, to the closing parenthesis, are one word.
                let mut inner = String::new();
                let mut inner_quote: Option<char> = None;
                at += 1;
                while at < chars.len() {
                    let c = chars[at];
                    match inner_quote {
                        Some(open) if c == open => inner_quote = None,
                        Some(_) => {}
                        None if c == '\'' || c == '"' => inner_quote = Some(c),
                        None if c == ')' => break,
                        None => {}
                    }
                    inner.push(c);
                    at += 1;
                }
                let elements: Vec<&str> = inner.split_whitespace().collect();
                word.push_str(&format!("({})", elements.join(" ")));
            }
            '(' => {
                end_word(&mut word, &mut words);
                end_command(&mut words, &mut commands);
            }
            _ => word.push(c),
        }
        at += 1;
    }
    end_word(&mut word, &mut words);
    end_command(&mut words, &mut commands);
    commands
}

/// Whether `word` is an assignment, `NAME=...`.
fn assignment(word: &str) -> bool {
    word.split_once('=').is_some_and(|(name, _)| {
        !name.is_empty()
            && !name.starts_with(|c: char| c.is_ascii_digit())
            && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    })
}

/// `value` without the quotes around it.
fn unquoted(value: &str) -> &str {
    for quote in ['\'', '"'] {
        if let Some(inner) = value
            .strip_prefix(quote)
            .and_then(|rest| rest.strip_suffix(quote))
        {
            return inner;
        }
    }
    value
}

/// One command a step runs: its words, from its program on, and the variables it runs with.
#[derive(Clone, Debug)]
struct Command {
    words: Vec<String>,
    env: BTreeMap<String, String>,
}

impl Command {
    fn text(&self) -> String {
        self.words.join(" ")
    }
}

/// The commands of the shell text `text` that are a step's work, in order, each with the variables
/// it runs with: `env` to start with, then the `export`s and `echo "K=V" >> "$GITHUB_ENV"` lines
/// before it (which also update `env` for what follows `text`, as `$GITHUB_ENV` does for later
/// steps; `github_env` collects the latter), and its own assignments. Plumbing, keywords and scalar
/// assignments are left out; an array assignment (`shim=(...)`, an argument list) is kept.
fn step_commands(
    text: &str,
    env: &BTreeMap<String, String>,
    github_env: &mut BTreeMap<String, String>,
) -> Vec<Command> {
    let mut env = env.clone();
    let mut found = Vec::new();
    for line in logical_lines(text) {
        for mut words in simple_commands(&line) {
            while words
                .first()
                .is_some_and(|w| KEYWORDS.contains(&w.as_str()))
            {
                words.remove(0);
            }
            let Some(first) = words.first() else {
                continue;
            };
            if first == "export" {
                for pair in &words[1..] {
                    if let Some((name, value)) = pair.split_once('=') {
                        env.insert(name.to_string(), unquoted(value).to_string());
                    }
                }
                continue;
            }
            if first == "echo" && words.len() == 4 && words[2] == ">>" {
                if unquoted(&words[3]) == "$GITHUB_ENV" {
                    if let Some((name, value)) = unquoted(&words[1]).split_once('=') {
                        github_env.insert(name.to_string(), value.to_string());
                    }
                }
                continue;
            }
            let mut own = env.clone();
            let mut rest = words.as_slice();
            if rest.iter().all(|w| assignment(w)) {
                // A statement of assignments alone: an array is an argument list, kept.
                if rest.iter().any(|w| w.contains("=(")) {
                    found.push(Command {
                        words: rest.to_vec(),
                        env: own,
                    });
                }
                continue;
            }
            loop {
                match rest.split_first() {
                    Some((word, tail)) if assignment(word) => {
                        let (name, value) = word.split_once('=').expect("an assignment");
                        own.insert(name.to_string(), unquoted(value).to_string());
                        rest = tail;
                    }
                    Some((word, tail)) if word == "env" || word == "sudo" => rest = tail,
                    _ => break,
                }
            }
            if rest
                .first()
                .is_some_and(|p| !PLUMBING.contains(&p.as_str()))
            {
                found.push(Command {
                    words: rest.to_vec(),
                    env: own,
                });
            }
        }
    }
    found
}

/// A step of ci.yml's job, as the test reads it.
#[derive(Debug, Default)]
struct CiStep {
    name: String,
    /// The step's `if:`, where it has one.
    condition: String,
    env: BTreeMap<String, String>,
    /// The step's `run:` text, dedented; empty for a step that `uses:` an action.
    run: String,
}

impl CiStep {
    /// Whether the step runs on the Linux runner: its `if:` names no other `runner.os`.
    fn on_linux(&self) -> bool {
        let named: Vec<&str> = (self.condition.split("runner.os == '").skip(1))
            .filter_map(|rest| rest.split_once('\''))
            .map(|(os, _)| os)
            .collect();
        named.is_empty() || named.contains(&"Linux")
    }
}

/// The workflow `text`'s job names, its `env:` and its steps, read line by line at the
/// indentation ci.yml writes them: jobs at 2 spaces under `jobs:`, steps at `      - `, a step's
/// keys at 8 spaces, and its `run: |` text and `env:` entries at 10.
fn workflow(text: &str) -> (Vec<String>, BTreeMap<String, String>, Vec<CiStep>) {
    let mut jobs = Vec::new();
    let mut env = BTreeMap::new();
    let mut steps: Vec<CiStep> = Vec::new();
    let mut section = "";
    let mut block: Option<&str> = None;
    for line in text.lines() {
        if !line.starts_with(' ') && !line.is_empty() {
            section = line.split(':').next().unwrap_or("");
            block = None;
            continue;
        }
        if section == "env" {
            if let Some((name, value)) = line.trim().split_once(": ") {
                if !line.trim_start().starts_with('#') {
                    env.insert(name.to_string(), unquoted(value.trim()).to_string());
                }
            }
            continue;
        }
        if section != "jobs" {
            continue;
        }
        if let Some(job) = line.strip_prefix("  ").filter(|l| !l.starts_with(' ')) {
            if let Some(name) = job.strip_suffix(':') {
                jobs.push(name.to_string());
            }
            block = None;
            continue;
        }
        if let Some(item) = line.strip_prefix("      - ") {
            steps.push(CiStep::default());
            block = None;
            let step = steps.last_mut().expect("a step");
            if let Some(name) = item.strip_prefix("name: ") {
                step.name = name.trim().to_string();
            }
            continue;
        }
        let Some(step) = steps.last_mut() else {
            continue;
        };
        if let Some(key) = line
            .strip_prefix("        ")
            .filter(|l| !l.starts_with(' '))
        {
            block = None;
            match key.split_once(':') {
                Some(("name", value)) => step.name = value.trim().to_string(),
                Some(("if", value)) => step.condition = value.trim().to_string(),
                Some(("env", "")) => block = Some("env"),
                Some(("run", value)) if value.trim() == "|" => block = Some("run"),
                Some(("run", value)) => step.run = format!("{}\n", value.trim()),
                _ => {}
            }
            continue;
        }
        match block {
            Some("run") if line.trim().is_empty() || line.starts_with("          ") => {
                step.run.push_str(line.get(10..).unwrap_or(""));
                step.run.push('\n');
            }
            Some("env") if line.starts_with("          ") => {
                let entry = line.trim();
                if let Some((name, value)) = entry.split_once(": ") {
                    if !entry.starts_with('#') {
                        step.env
                            .insert(name.to_string(), unquoted(value.trim()).to_string());
                    }
                }
            }
            _ => block = None,
        }
    }
    (jobs, env, steps)
}

/// A step of a gate script: its name and its commands.
#[derive(Debug)]
struct GateStep {
    name: String,
    commands: Vec<Command>,
}

/// The steps of the gate script `text`, in order: each `step "NAME" COMMAND...` call at the top
/// level, whose commands are those of the function it calls where `COMMAND` names one defined in
/// the script (`NAME() {` to the `}` that closes it at the line's start), else `COMMAND` itself;
/// each runs with the script's top-level `export`s.
fn gate_steps(text: &str) -> Vec<GateStep> {
    let mut functions: BTreeMap<String, String> = BTreeMap::new();
    let mut top = String::new();
    let mut lines = text.lines();
    while let Some(line) = lines.next() {
        let function = (line.strip_suffix("() {")).filter(|name| assignment(&format!("{name}=")));
        match function {
            Some(name) => {
                let body: Vec<&str> = lines.by_ref().take_while(|line| *line != "}").collect();
                functions.insert(name.to_string(), body.join("\n"));
            }
            None => {
                top.push_str(line);
                top.push('\n');
            }
        }
    }
    let mut env = BTreeMap::new();
    let mut steps = Vec::new();
    for line in logical_lines(&top) {
        let commands = simple_commands(&line);
        let Some(words) = commands.first() else {
            continue;
        };
        if words.first().is_some_and(|w| w == "export") {
            for pair in &words[1..] {
                if let Some((name, value)) = pair.split_once('=') {
                    env.insert(name.to_string(), unquoted(value).to_string());
                }
            }
            continue;
        }
        if words.len() < 3 || words[0] != "step" {
            continue;
        }
        let name = unquoted(&words[1]).to_string();
        let called = words[2..].join(" ");
        let body = match words[2..] {
            [ref function] => functions.get(function).cloned().unwrap_or(called),
            _ => called,
        };
        let commands = step_commands(&body, &env, &mut BTreeMap::new());
        steps.push(GateStep { name, commands });
    }
    steps
}

/// The gate command `gate`'s words less the words the gate adds to the ci.yml command `ci`: its
/// build share (`-j "$jobs"`, `--build-jobs "$jobs"`), the crate directory of a binary the
/// container built (`--env CARGO_MANIFEST_DIR=...`), and a build's messages written to a file
/// (`--message-format json-render-diagnostics`, and a redirection `> FILE` where `ci` has none).
fn gate_words(gate: &[String], ci: &[String]) -> Vec<String> {
    let mut kept = Vec::new();
    let mut at = 0;
    while at < gate.len() {
        let next = gate.get(at + 1).map(String::as_str).unwrap_or("");
        let added = match gate[at].as_str() {
            "-j" | "--build-jobs" => next == "\"$jobs\"",
            "--env" => next.starts_with("CARGO_MANIFEST_DIR="),
            "--message-format" => next == "json-render-diagnostics",
            ">" => !ci.iter().any(|w| w == ">"),
            _ => false,
        };
        if added {
            at += 2;
        } else {
            kept.push(gate[at].clone());
            at += 1;
        }
    }
    kept
}

/// Whether the gate command `gate` runs the ci.yml command `ci`: the same words, less the ones the
/// gate adds; and for `cargo`, ci.yml's variables at its values, but for `CARGO_TARGET_DIR`. Where
/// it does not, why.
fn runs_as_ci(gate: &Command, ci: &Command) -> Result<(), String> {
    if gate_words(&gate.words, &ci.words) != ci.words {
        return Err(format!(
            "ci.yml runs `{}`, the gate `{}`",
            ci.text(),
            gate.text()
        ));
    }
    if ci.words[0] == "cargo" {
        for (name, value) in &ci.env {
            let theirs = gate.env.get(name);
            if name != "CARGO_TARGET_DIR" && theirs != Some(value) {
                return Err(format!(
                    "ci.yml runs `{}` with {name}={value:?}, the gate with {name}={theirs:?}",
                    ci.text()
                ));
            }
        }
    }
    Ok(())
}

/// Whether the words `words` start with `head`.
fn starts(words: &[String], head: &[&str]) -> bool {
    words.len() >= head.len() && words.iter().zip(head).all(|(word, head)| word == head)
}

/// Whether `command` installs the runner's tools: `rustup toolchain install`, `apt-get install`.
fn installs(command: &Command) -> bool {
    starts(&command.words, &["rustup", "toolchain", "install"])
        || starts(&command.words, &["apt-get", "install"])
}

/// What the gate's image installs, from its Dockerfile `text`: its `ARG` defaults, and the
/// commands of its `RUN` instructions.
fn image(text: &str) -> (BTreeMap<String, String>, Vec<Command>) {
    let mut args = BTreeMap::new();
    let mut commands = Vec::new();
    for line in logical_lines(text) {
        if let Some(arg) = line.strip_prefix("ARG ") {
            if let Some((name, value)) = arg.trim().split_once('=') {
                args.insert(name.to_string(), value.to_string());
            }
        } else if let Some(run) = line.strip_prefix("RUN ") {
            commands.extend(step_commands(run, &BTreeMap::new(), &mut BTreeMap::new()));
        }
    }
    (args, commands)
}

/// The problems with the image for ci.yml's step `step`, which installs the runner's tools: a
/// package its `apt-get install` names that the image does not install, and for `rustup toolchain
/// install`, a toolchain or a component of `rust-toolchain.toml`'s (`toolchain`) the image does not
/// install.
fn image_problems(
    step: &CiStep,
    commands: &[Command],
    dockerfile: &str,
    toolchain: &str,
) -> Vec<String> {
    let (args, image) = image(dockerfile);
    let mut problems = Vec::new();
    let image_packages: Vec<&String> = (image.iter())
        .filter(|c| starts(&c.words, &["apt-get", "install"]))
        .flat_map(|c| &c.words[2..])
        .collect();
    let rustup_init = image
        .iter()
        .find(|c| c.words.iter().any(|w| w == "--default-toolchain"));
    for command in commands.iter().filter(|c| installs(c)) {
        if command.words[0] == "apt-get" {
            for package in command.words[2..].iter().filter(|w| !w.starts_with('-')) {
                if !image_packages.contains(&package) {
                    problems.push(format!(
                        "{}: the image does not install {package}",
                        step.name
                    ));
                }
            }
            continue;
        }
        let toml = |key: &str| {
            (toolchain.lines())
                .find_map(|line| line.strip_prefix(key))
                .and_then(|rest| rest.trim_start().strip_prefix('='))
                .map(str::trim)
                .unwrap_or("")
                .to_string()
        };
        let channel = unquoted(&toml("channel")).to_string();
        let components: Vec<String> = (toml("components").trim_matches(['[', ']']).split(','))
            .map(|c| unquoted(c.trim()).to_string())
            .filter(|c| !c.is_empty())
            .collect();
        let Some(init) = rustup_init else {
            problems.push(format!(
                "{}: the image installs no Rust toolchain",
                step.name
            ));
            continue;
        };
        let words = &init.words;
        let named = (words.iter().position(|w| w == "--default-toolchain"))
            .and_then(|at| words.get(at + 1))
            .map(|w| unquoted(w).to_string())
            .unwrap_or_default();
        let arg = (named.strip_prefix("${").and_then(|n| n.strip_suffix('}'))).map(str::to_string);
        let installed = match arg {
            Some(arg) => args.get(&arg).cloned().unwrap_or_default(),
            None => named,
        };
        if installed != channel {
            problems.push(format!(
                "{}: the image installs the toolchain {installed:?}, rust-toolchain.toml names \
                 {channel:?}",
                step.name
            ));
        }
        let image_components: Vec<&String> = (words.windows(2))
            .filter(|pair| pair[0] == "-c")
            .map(|pair| &pair[1])
            .collect();
        for component in components.iter().filter(|c| !image_components.contains(c)) {
            problems.push(format!(
                "{}: the image's toolchain has no {component}, which rust-toolchain.toml names",
                step.name
            ));
        }
    }
    problems
}

/// The gate scripts, in the order `scripts/linux-gate` runs them.
const CONTAINER: &str = "scripts/linux-gate-ci";
const HOST: &str = "scripts/linux-gate-ci-device";

/// Every way the gate scripts `container` and `host` (by their texts) differ from the Linux steps
/// of the workflow `ci`, with `dockerfile` and `toolchain` the image's definition and
/// `rust-toolchain.toml`: one line each.
fn problems(
    ci: &str,
    container: &str,
    host: &str,
    dockerfile: &str,
    toolchain: &str,
) -> Vec<String> {
    let (jobs, job_env, steps) = workflow(ci);
    let mut problems = Vec::new();
    if jobs != ["test"] {
        problems.push(format!(
            "ci.yml's jobs are {jobs:?}; this test reads one, `test`, whose matrix holds the Linux \
             runner: read the others too"
        ));
    }
    let container = gate_steps(container);
    let host = gate_steps(host);
    let mut env = job_env;
    let mut held: Vec<(String, bool, Vec<Command>)> = Vec::new();
    for step in steps.iter().filter(|s| s.on_linux() && !s.run.is_empty()) {
        let mut github_env = BTreeMap::new();
        let mut step_env = env.clone();
        step_env.extend(step.env.clone());
        let commands = step_commands(&step.run, &step_env, &mut github_env);
        if commands.iter().any(installs) {
            problems.extend(image_problems(step, &commands, dockerfile, toolchain));
        } else {
            let device = commands.iter().any(|c| c.words[0] == IMAGE);
            held.push((step.name.clone(), device, commands));
        }
        env.extend(github_env);
    }
    // The container's own steps, which ci.yml does not name: where a device step's builds run.
    let own: Vec<&Command> = (container.iter())
        .filter(|s| !steps.iter().any(|c| c.name == s.name))
        .flat_map(|s| &s.commands)
        .collect();
    let mut own_at = 0;
    let mut last: Option<(usize, &str)> = None;
    for (name, device, commands) in &held {
        let device = *device;
        let (script, in_script) = if device {
            (HOST, &host)
        } else {
            (CONTAINER, &container)
        };
        // Where the gate runs it: its script, and its place in the gate's order.
        let mut places: Vec<(&str, usize)> = Vec::new();
        for (found_in, gate, base) in [(CONTAINER, &container, 0), (HOST, &host, container.len())] {
            for (at, step) in gate.iter().enumerate() {
                if &step.name == name {
                    places.push((found_in, base + at));
                }
            }
        }
        let Some(&(found_in, order)) = places.first() else {
            problems.push(format!("{name}: not a step of {script}"));
            continue;
        };
        if places.len() > 1 {
            problems.push(format!("{name}: a step of the gate {} times", places.len()));
        }
        if found_in != script {
            problems.push(format!(
                "{name}: a step of {found_in}, but {}",
                if device {
                    "its commands call the lavapipe image: it runs on the host"
                } else {
                    "its commands call no device: it runs in the container"
                }
            ));
            continue;
        }
        if let Some((before, previous)) = last {
            if order < before {
                problems.push(format!(
                    "{name}: the gate runs it before {previous}, ci.yml after it"
                ));
            }
        }
        last = Some((order, name.as_str()));
        let gate = &(in_script.iter().find(|s| &s.name == name))
            .expect("found")
            .commands;
        let mut next = 0;
        for command in commands {
            if let Some(theirs) = gate.get(next) {
                match runs_as_ci(theirs, command) {
                    Ok(()) => {
                        next += 1;
                        continue;
                    }
                    Err(why) if !device => {
                        problems.push(format!("{name}: {why}"));
                        next += 1;
                        continue;
                    }
                    Err(_) => {}
                }
            }
            let built = match device {
                true => (own[own_at..].iter()).position(|c| runs_as_ci(c, command).is_ok()),
                false => None,
            };
            match built {
                Some(at) => own_at += at + 1,
                None => problems.push(format!(
                    "{name}: the gate does not run `{}`{}",
                    command.text(),
                    if device {
                        " (in its step, or in the container's own before it)"
                    } else {
                        ""
                    }
                )),
            }
        }
        for extra in &gate[next.min(gate.len())..] {
            problems.push(format!(
                "{name}: the gate runs `{}`, which ci.yml's step does not",
                extra.text()
            ));
        }
    }
    problems
}

#[test]
fn the_shell_reader_splits_commands_as_the_shell_does() {
    let text = "# a comment\nset -euo pipefail\nfor t in a b; do\n  echo \"::group::$t\"\n  \
        RUSTFLAGS='-D w --cfg x' cargo clippy --target \"$t\" \\\n    -j \"$jobs\" -- -D warnings \
        > \"$log\" 2>&1 || true\n  n=$(grep -c '^error: (x)' \"$log\" || true)\ndone\n\
        shim=(--env A=\"$m\"  --env B=/b)\nexport RUSTFLAGS='-Dwarnings --cfg y'\n\
        echo \"K=1\" >> \"$GITHUB_ENV\"\ncat <<'PY'\nimport json # not shell\nPY\nexit 1\n";
    let mut github_env = BTreeMap::new();
    let base = BTreeMap::from([("RUSTFLAGS".to_string(), "-Dwarnings".to_string())]);
    let commands = step_commands(text, &base, &mut github_env);
    let words: Vec<String> = commands.iter().map(Command::text).collect();
    assert_eq!(
        words,
        [
            "for t in a b",
            "cargo clippy --target \"$t\" -j \"$jobs\" -- -D warnings > \"$log\" 2>&1",
            "grep -c '^error: (x)' \"$log\"",
            "shim=(--env A=\"$m\" --env B=/b)",
        ]
    );
    assert_eq!(commands[1].env["RUSTFLAGS"], "-D w --cfg x");
    assert_eq!(commands[2].env["RUSTFLAGS"], "-Dwarnings");
    assert_eq!(github_env["K"], "1");
}

#[test]
fn the_workflow_reader_reads_linux_steps_their_env_and_commands() {
    let ci = "env:\n  RUSTFLAGS: -Dwarnings\njobs:\n  test:\n    steps:\n      - uses: a/b@v1\n\n      \
        - name: Mac\n        if: runner.os == 'macOS'\n        run: brew install x\n      \
        - name: Docs\n        env:\n          # a comment\n          RUSTDOCFLAGS: -Dwarnings\n        \
        run: cargo doc\n\n      # A comment between steps.\n      - name: Device\n        \
        if: runner.os == 'Linux'\n        run: |\n          set -euo pipefail\n          \
        scripts/lavapipe-image/lavapipe-image ensure\n\n          echo done\n      \
        - name: Cache\n        uses: c/d@v2\n";
    let (jobs, env, steps) = workflow(ci);
    assert_eq!(jobs, ["test"]);
    assert_eq!(env["RUSTFLAGS"], "-Dwarnings");
    let linux: Vec<&str> = (steps.iter())
        .filter(|s| s.on_linux() && !s.run.is_empty())
        .map(|s| s.name.as_str())
        .collect();
    assert_eq!(linux, ["Docs", "Device"]);
    assert_eq!(steps[2].env["RUSTDOCFLAGS"], "-Dwarnings");
    assert_eq!(
        steps[3].run,
        "set -euo pipefail\nscripts/lavapipe-image/lavapipe-image ensure\n\necho done\n"
    );
}

/// A small workflow and the gate scripts that run it as it is, for the comparison's own tests.
const CI: &str = "env:\n  RUSTFLAGS: -Dwarnings\njobs:\n  test:\n    steps:\n      \
    - name: Install Rust\n        run: rustup toolchain install\n      \
    - name: Tools\n        if: runner.os == 'Linux'\n        run: |\n          \
    sudo apt-get install -y llvm\n          echo \"PINNED=1\" >> \"$GITHUB_ENV\"\n      \
    - name: Clippy\n        run: cargo clippy --workspace -- -D warnings\n      \
    - name: Docs\n        env:\n          RUSTDOCFLAGS: -Dwarnings\n        run: |\n          \
    for t in a b; do\n            cargo doc --target \"$t\" --no-deps\n          done\n      \
    - name: Device tests\n        if: runner.os == 'Linux'\n        run: |\n          \
    cargo nextest archive --archive-file \"$out/a.tar.zst\"\n          \
    scripts/lavapipe-image/lavapipe-image nextest \"$out/a.tar.zst\" --no-fail-fast\n";
const CONTAINER_SCRIPT: &str = "export RUSTFLAGS=-Dwarnings\nexport PINNED=1\n\
    docs() {\n    local t\n    for t in a b; do\n        RUSTDOCFLAGS=-Dwarnings cargo doc \
    --target \"$t\" --no-deps -j \"$jobs\"\n    done\n}\nbuilds() {\n    cargo nextest archive \
    --archive-file \"$out/a.tar.zst\" --build-jobs \"$jobs\"\n}\n\
    step \"Clippy\" cargo clippy --workspace -j \"$jobs\" -- -D warnings\nstep \"Docs\" docs\n\
    step \"Build\" builds\n";
const HOST_SCRIPT: &str = "step \"Device tests\" \\\n    \
    scripts/lavapipe-image/lavapipe-image nextest \"$out/a.tar.zst\" --no-fail-fast\n";
const DOCKERFILE: &str = "ARG RUST_VERSION=nightly-1\nRUN set -eux; \\\n    \
    apt-get install -y --no-install-recommends \\\n        llvm clang; \\\n    \
    CARGO_HOME=/c sh rustup-init.sh -y --default-toolchain \"${RUST_VERSION}\" -c clippy\n";
const TOOLCHAIN: &str = "[toolchain]\nchannel = \"nightly-1\"\ncomponents = [\"clippy\"]\n";

#[test]
fn a_gate_that_runs_the_workflow_as_it_is_has_no_problem() {
    let found = problems(CI, CONTAINER_SCRIPT, HOST_SCRIPT, DOCKERFILE, TOOLCHAIN);
    assert!(found.is_empty(), "{found:#?}");
}

#[test]
fn each_way_a_gate_departs_from_the_workflow_is_a_problem() {
    let cases: [(&str, &str, &str, &str, &str, &str); 9] = [
        (
            "a step left out",
            CI,
            &CONTAINER_SCRIPT.replace("step \"Clippy\"", "#"),
            HOST_SCRIPT,
            DOCKERFILE,
            "Clippy: not a step of scripts/linux-gate-ci",
        ),
        (
            "a flag left out",
            CI,
            &CONTAINER_SCRIPT.replace(" --no-deps", ""),
            HOST_SCRIPT,
            DOCKERFILE,
            "Docs: ci.yml runs `cargo doc --target \"$t\" --no-deps`, the gate `cargo doc --target \
             \"$t\" -j \"$jobs\"`",
        ),
        (
            "a flag added",
            CI,
            &CONTAINER_SCRIPT.replace("--workspace", "--workspace --release"),
            HOST_SCRIPT,
            DOCKERFILE,
            "Clippy: ci.yml runs `cargo clippy --workspace -- -D warnings`, the gate `cargo clippy \
             --workspace --release -j \"$jobs\" -- -D warnings`",
        ),
        (
            "a loop's list cut",
            CI,
            &CONTAINER_SCRIPT.replace("in a b", "in a"),
            HOST_SCRIPT,
            DOCKERFILE,
            "Docs: ci.yml runs `for t in a b`, the gate `for t in a`",
        ),
        (
            "a step's variable left out",
            CI,
            &CONTAINER_SCRIPT.replace("RUSTDOCFLAGS=-Dwarnings ", ""),
            HOST_SCRIPT,
            DOCKERFILE,
            "Docs: ci.yml runs `cargo doc --target \"$t\" --no-deps` with \
             RUSTDOCFLAGS=\"-Dwarnings\", the gate with RUSTDOCFLAGS=None",
        ),
        (
            "a device step's build left out",
            CI,
            &CONTAINER_SCRIPT.replace("step \"Build\" builds\n", ""),
            HOST_SCRIPT,
            DOCKERFILE,
            "Device tests: the gate does not run `cargo nextest archive --archive-file \
             \"$out/a.tar.zst\"` (in its step, or in the container's own before it)",
        ),
        (
            "steps out of order",
            CI,
            &CONTAINER_SCRIPT.replace(
                "step \"Clippy\" cargo clippy --workspace -j \"$jobs\" -- -D warnings\nstep \
                 \"Docs\" docs\n",
                "step \"Docs\" docs\nstep \"Clippy\" cargo clippy --workspace -j \"$jobs\" -- -D \
                 warnings\n",
            ),
            HOST_SCRIPT,
            DOCKERFILE,
            "Docs: the gate runs it before Clippy, ci.yml after it",
        ),
        (
            "a device step in the container",
            CI,
            &format!("{CONTAINER_SCRIPT}{HOST_SCRIPT}"),
            "",
            DOCKERFILE,
            "Device tests: a step of scripts/linux-gate-ci, but its commands call the lavapipe \
             image: it runs on the host",
        ),
        (
            "a package the image lacks",
            CI,
            CONTAINER_SCRIPT,
            HOST_SCRIPT,
            &DOCKERFILE.replace("llvm ", ""),
            "Tools: the image does not install llvm",
        ),
    ];
    for (what, ci, container, host, dockerfile, want) in cases {
        let found = problems(ci, container, host, dockerfile, TOOLCHAIN);
        assert_eq!(found, [want], "{what}");
    }
    let found = problems(
        CI,
        CONTAINER_SCRIPT,
        HOST_SCRIPT,
        DOCKERFILE,
        &TOOLCHAIN.replace("nightly-1", "nightly-2"),
    );
    assert_eq!(
        found,
        ["Install Rust: the image installs the toolchain \"nightly-1\", rust-toolchain.toml names \
          \"nightly-2\""]
    );
}

#[test]
fn the_gate_runs_every_linux_step_of_ci_as_ci_does() {
    let root = metal2vulkan_devtools::workspace_dir();
    let read = |name: &str| fs::read_to_string(root.join(name)).unwrap_or_default();
    let ci = read(".github/workflows/ci.yml");
    let (_, _, steps) = workflow(&ci);
    let device = (steps.iter())
        .filter(|s| s.on_linux() && s.run.contains(IMAGE))
        .count();
    assert!(
        device > 0 && steps.iter().any(|s| !s.on_linux()),
        "ci.yml shows no device step or no step off Linux: the parse is looking in the wrong place"
    );
    let found = problems(
        &ci,
        &read(CONTAINER),
        &read(HOST),
        &read("scripts/linux-gate.Dockerfile"),
        &read("rust-toolchain.toml"),
    );
    assert!(
        found.is_empty(),
        "ci.yml's Linux steps the gate does not run as ci.yml does ({}):\n  {}",
        found.len(),
        found.join("\n  ")
    );
}
