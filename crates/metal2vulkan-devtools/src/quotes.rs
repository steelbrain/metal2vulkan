//! Code a document shows, held to the file a test runs: the READMEs and the guides quote an
//! example, and never hold code of their own.

use std::path::Path;

/// The trimmed, non-empty lines of `text`.
fn lines(text: &str) -> Vec<&str> {
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect()
}

/// The body of each block of `document` fenced as `language`, in order.
///
/// # Panics
///
/// Where a block has no end.
pub fn blocks<'a>(document: &'a str, language: &str) -> Vec<&'a str> {
    let open = format!("```{language}\n");
    let mut found = Vec::new();
    let mut rest = document;
    while let Some(start) = rest.find(&open) {
        let body = &rest[start + open.len()..];
        let end = body.find("```").expect("a code block without an end");
        found.push(&body[..end]);
        rest = &body[end + 3..];
    }
    found
}

/// Holds every ```` ```rust ```` block of the file `document` to the file `example`: each run of
/// lines between `// ...` elisions stands in it, contiguously and in order, but for indentation and
/// blank lines. Both are paths from the workspace's root.
///
/// # Panics
///
/// Where a block holds other lines, or the document has no such block.
pub fn assert_quoted(document: &str, example: &str) {
    let read = |path: &str| {
        let path = crate::workspace_dir().join(Path::new(path));
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
    };
    let (text, source) = (read(document), read(example));
    if let Err(run) = quoted(&text, &source) {
        panic!("{document} shows lines {example} does not hold (in this order):\n{run}");
    }
}

/// Whether each ```` ```rust ```` block of `text` is quoted from `source`; the first run of lines
/// that is not.
fn quoted(text: &str, source: &str) -> Result<(), String> {
    let source = lines(source);
    let blocks = blocks(text, "rust");
    if blocks.is_empty() {
        return Err("(no ```rust block)".to_owned());
    }
    for block in blocks {
        let mut from = 0;
        for run in block.split("// ...") {
            let run = lines(run);
            if run.is_empty() {
                continue;
            }
            let at = (from..=source.len().saturating_sub(run.len()))
                .find(|&i| source[i..i + run.len()] == run[..])
                .ok_or_else(|| run.join("\n"))?;
            from = at + run.len();
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A document quotes in order and leaves out with `// ...`; a changed line, an earlier line
    /// after a later one and a document with no block are each told.
    #[test]
    fn a_quote_is_held_to_its_source() {
        let source = "fn main() {\n    one();\n\n    two();\n    three();\n}\n";
        let document = |code: &str| format!("Text.\n\n```rust\n{code}\n```\n");
        for held in ["one();\ntwo();", "one();\n// ...\nthree();"] {
            assert_eq!(quoted(&document(held), source), Ok(()), "{held}");
        }
        for (wrong, told) in [
            ("one();\nthree();", "one();\nthree();"),
            ("three();\n// ...\none();", "one();"),
        ] {
            assert_eq!(quoted(&document(wrong), source), Err(told.to_owned()));
        }
        assert!(quoted("no code", source).is_err());
        assert!(quoted("```sh\none();\n```\n", source).is_err());
    }
}
