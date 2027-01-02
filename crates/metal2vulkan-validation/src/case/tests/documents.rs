//! The documents hold together: every relative link and anchor in a Markdown file of the
//! repository leads somewhere, no page is too large to read on GitHub, `docs/README.md` lists every
//! page under `docs/`, and every page a source names is there.

use super::prose::documents;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

/// The most bytes of a page somebody writes.
const WRITTEN: u64 = 200 << 10;

/// The most bytes of a page a script writes. GitHub shows the first 500 KiB of a README.
const GENERATED: u64 = 400 << 10;

/// The pages a script writes.
const SCRIPTED: [&str; 3] = [
    "docs/CONFORMANCE-COVERAGE.md",
    "docs/METAL-COVERAGE.md",
    "docs/REFUSALS.md",
];

/// A link to a file of this repository that holds wherever the page is shown: a published crate's
/// README is shown outside the repository too.
const WEB: &str = "https://github.com/steelbrain/metal2vulkan/blob/HEAD/";

/// `text`'s lines, those of a fenced block empty.
fn unfenced(text: &str) -> Vec<&str> {
    let mut fenced = false;
    (text.lines())
        .map(|line| {
            let fence = line.trim_start().starts_with("```");
            fenced ^= fence;
            if fence || fenced {
                ""
            } else {
                line
            }
        })
        .collect()
}

/// `text` with each `[words](target)` its words alone.
fn without_links(text: &str) -> String {
    let (mut out, mut rest) = (String::new(), text);
    while let Some(start) = rest.find('[') {
        let linked = rest[start..].split_once("](").and_then(|(words, after)| {
            let (_, after) = after.split_once(')')?;
            Some((&words[1..], after))
        });
        out += &rest[..start];
        match linked {
            Some((words, after)) => {
                out += words;
                rest = after;
            }
            None => {
                out.push('[');
                rest = &rest[start + 1..];
            }
        }
    }
    out + rest
}

/// The anchors of a page: its headings' as GitHub names them, and each `<a id="...">`'s.
fn anchors(text: &str) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    let mut met: BTreeMap<String, usize> = BTreeMap::new();
    for line in unfenced(text) {
        let words = line.trim_start_matches('#');
        if words.len() < line.len() && words.starts_with(' ') {
            let name: String = without_links(words.trim())
                .to_lowercase()
                .chars()
                .filter(|&c| c.is_alphanumeric() || matches!(c, '-' | '_' | ' '))
                .map(|c| if c == ' ' { '-' } else { c })
                .collect();
            let before = met.entry(name.clone()).or_default();
            found.insert(match *before {
                0 => name,
                n => format!("{name}-{n}"),
            });
            *before += 1;
        }
        for id in line.split("<a id=\"").skip(1) {
            found.insert(id.split('"').next().unwrap_or_default().to_owned());
        }
    }
    found
}

/// The targets of a page's links that lead into the repository, with their lines: what stands
/// between `](` and `)` outside a code span, but for an address elsewhere.
fn links(text: &str) -> Vec<(usize, String)> {
    let mut found = Vec::new();
    for (at, line) in unfenced(text).into_iter().enumerate() {
        let plain: Vec<&str> = line.split('`').step_by(2).collect();
        for target in plain.join("`").split("](").skip(1) {
            let target = target.split(')').next().unwrap_or_default();
            if target.starts_with(WEB) || !target.contains(':') {
                found.push((at + 1, target.to_owned()));
            }
        }
    }
    found
}

/// `path` with its `..` taken, as a browser takes them.
fn plain(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for part in path.components() {
        match part {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            part => out.push(part),
        }
    }
    out
}

#[test]
fn every_link_and_anchor_of_a_document_leads_somewhere() {
    let root = metal2vulkan_devtools::workspace_dir();
    let (mut read, mut broken) = (0, Vec::new());
    let mut known: BTreeMap<PathBuf, BTreeSet<String>> = BTreeMap::new();
    let pages = documents();
    assert!(
        pages.contains(&root.join("AGENTS.md")),
        "AGENTS.md not read"
    );
    for page in pages {
        let text = fs::read_to_string(&page).expect("a document");
        for (line, target) in links(&text) {
            read += 1;
            let (path, anchor) = target.split_once('#').unwrap_or((&target, ""));
            let to = match path.strip_prefix(WEB) {
                Some(path) => root.join(path),
                None if path.is_empty() => page.clone(),
                None => page.with_file_name("").join(path),
            };
            let to = plain(&to);
            let holds = to.exists()
                && (anchor.is_empty()
                    || known
                        .entry(to.clone())
                        .or_insert_with(|| anchors(&fs::read_to_string(&to).unwrap_or_default()))
                        .contains(anchor));
            if !holds {
                broken.push(format!("{}:{line}: {target}", page.display()));
            }
        }
    }
    assert!(read > 400, "{read} links read");
    assert!(
        broken.is_empty(),
        "{} link(s) lead nowhere:\n{}",
        broken.len(),
        broken.join("\n")
    );
}

#[test]
fn no_document_is_too_large_to_read() {
    let root = metal2vulkan_devtools::workspace_dir();
    for page in documents() {
        let bytes = fs::metadata(&page).expect("a document").len();
        let most = if SCRIPTED.iter().any(|name| page == root.join(name)) {
            GENERATED
        } else {
            WRITTEN
        };
        assert!(
            bytes <= most,
            "{} holds {bytes} bytes, past {most}: split it by subject, and list the new page in \
             docs/README.md",
            page.display()
        );
    }
}

#[test]
fn the_index_lists_every_page() {
    let docs = metal2vulkan_devtools::workspace_dir().join("docs");
    let index = docs.join("README.md");
    let text = fs::read_to_string(&index).expect("docs/README.md");
    let listed: BTreeSet<PathBuf> = (links(&text).into_iter())
        .map(|(_, target)| plain(&docs.join(target.split('#').next().unwrap_or_default())))
        .collect();
    let missing: Vec<PathBuf> = (documents().into_iter())
        .filter(|page| page.starts_with(&docs) && *page != index)
        .filter(|page| !listed.contains(page))
        .collect();
    assert!(
        missing.is_empty(),
        "docs/README.md does not list {missing:?}"
    );
}

/// `prose.rs` is not read: it names the pages that must not be there.
#[test]
fn every_page_a_source_names_is_there() {
    fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
        for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
            let (path, name) = (entry.path(), entry.file_name());
            if entry.file_type().is_ok_and(|kind| kind.is_dir()) {
                if !matches!(
                    name.to_str(),
                    Some("target" | "corpus" | "fixtures" | "recordings")
                ) {
                    sources(&path, out);
                }
            } else if path.extension().is_some_and(|ext| ext == "rs") && name != "prose.rs" {
                out.push(path);
            }
        }
    }
    let root = metal2vulkan_devtools::workspace_dir();
    let mut files = Vec::new();
    sources(&root.join("crates"), &mut files);
    let (mut read, mut missing) = (0, Vec::new());
    for file in files {
        let text = fs::read_to_string(&file).expect("a source");
        for (at, line) in text.lines().enumerate() {
            for name in line.split("docs/").skip(1) {
                let end = name
                    .find(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '/' | '-' | '.')))
                    .unwrap_or(name.len());
                let Some((name, _)) = name[..end].split_once(".md") else {
                    continue;
                };
                read += 1;
                if !root.join(format!("docs/{name}.md")).exists() {
                    missing.push(format!("{}:{}: docs/{name}.md", file.display(), at + 1));
                }
            }
        }
    }
    assert!(read > 200, "{read} names read");
    assert!(
        missing.is_empty(),
        "a source names a page that is not there:\n{}",
        missing.join("\n")
    );
}

#[test]
fn a_heading_s_anchor_is_github_s() {
    let page = "# Shared memory's coherence\n## 64-bit image atomics\n```\n# not one\n```\n\
                ### `probes/`\n## More\n## More\n## [API.md](API.md), section\n\
                | <a id=\"old-name\"></a>Old |\n";
    let found = anchors(page);
    let named = [
        "shared-memorys-coherence",
        "64-bit-image-atomics",
        "probes",
        "more",
        "more-1",
        "apimd-section",
        "old-name",
    ];
    assert_eq!(found, named.into_iter().map(String::from).collect());
    let linked = "[a](B.md#c) and `[no](here)`, [d](https://example.org/x)\n[e](#f)\n";
    let links = links(linked);
    assert_eq!(links, [(1, "B.md#c".to_owned()), (2, "#f".to_owned())]);
}
