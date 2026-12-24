//! LLVM IR text helpers of validation's AIR readers (`meta`, the call inventory),
//! moved from the product with them: top-level splitting, comments, delimiters, and what marks an
//! AIR static initializer (the `air.static_init` section, the AIR ABI's own statement of what the
//! function is, never its Itanium name).

pub(crate) fn split_top_level(s: &str, sep: char) -> Vec<&str> {
    let mut depth = 0i32;
    let mut start = 0usize;
    let mut out = Vec::new();
    let mut in_string = false;
    let mut escaped = false;
    for (i, c) in s.char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_string = false;
            }
            continue;
        }
        if c == '"' {
            in_string = true;
            continue;
        }
        match c {
            '<' | '[' | '{' | '(' => depth += 1,
            '>' | ']' | '}' | ')' => depth -= 1,
            _ if c == sep && depth == 0 => {
                out.push(s[start..i].trim());
                start = i + c.len_utf8();
            }
            _ => {}
        }
    }
    out.push(s[start..].trim());
    out
}

pub(crate) fn split_top_level_whitespace(s: &str) -> Vec<&str> {
    let mut depth = 0i32;
    let mut start = None;
    let mut out = Vec::new();
    let mut in_string = false;
    let mut escaped = false;
    for (i, c) in s.char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_string = false;
            }
            continue;
        }
        if c == '"' {
            if start.is_none() {
                start = Some(i);
            }
            in_string = true;
            continue;
        }
        match c {
            '<' | '[' | '{' | '(' => {
                if start.is_none() {
                    start = Some(i);
                }
                depth += 1;
            }
            '>' | ']' | '}' | ')' => depth -= 1,
            c if c.is_whitespace() && depth == 0 => {
                if let Some(st) = start.take() {
                    out.push(&s[st..i]);
                }
            }
            _ => {
                if start.is_none() {
                    start = Some(i);
                }
            }
        }
    }
    if let Some(st) = start {
        out.push(&s[st..]);
    }
    out
}

pub(crate) fn strip_comment(s: &str) -> &str {
    let mut in_string = false;
    let mut escaped = false;
    for (i, c) in s.char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_string = false;
            }
            continue;
        }
        if c == '"' {
            in_string = true;
            continue;
        }
        if c == ';' {
            return &s[..i];
        }
    }
    s
}

pub(crate) fn matching_paren(s: &str, open: usize) -> Option<usize> {
    matching_delim(s, open, '(', ')')
}

pub(crate) fn matching_delim(s: &str, open: usize, left: char, right: char) -> Option<usize> {
    if s[open..].chars().next()? != left {
        return None;
    }
    let mut depth = 0i32;
    for (i, c) in s.char_indices().skip_while(|(i, _)| *i < open) {
        if c == left {
            depth += 1;
        } else if c == right {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
    }
    None
}

/// The section AIR places a translation unit's static initializer in.
pub(crate) const AIR_STATIC_INIT_SECTION: &str = "air.static_init";

/// Whether a `define` header line declares an AIR static initializer.
///
/// For readers that still work on IR text. The section attribute follows the parameter list, so the
/// search starts after it: a parameter default or a quoted symbol name is not an attribute, and
/// scanning the whole line would let one masquerade as the marker.
pub(crate) fn define_line_declares_static_initializer(line: &str) -> bool {
    attribute_tail(line).is_some_and(tail_declares_static_init_section)
}

/// Whether the attribute tail of a `define` header — everything after the parameter list — carries
/// the `air.static_init` section attribute.
pub(crate) fn tail_declares_static_init_section(tail: &str) -> bool {
    let mut rest = tail;
    while let Some(at) = rest.find("section ") {
        let after = rest[at + "section ".len()..].trim_start();
        if let Some(quoted) = after.strip_prefix('"') {
            if let Some(end) = quoted.find('"') {
                if &quoted[..end] == AIR_STATIC_INIT_SECTION {
                    return true;
                }
            }
        }
        rest = &rest[at + "section ".len()..];
    }
    false
}

/// The part of a `define` header line that follows the parameter list, or `None` if the line has no
/// balanced parameter list. Quoted spans are skipped so a `(` or `)` inside a quoted symbol name
/// cannot unbalance the scan.
fn attribute_tail(line: &str) -> Option<&str> {
    let mut depth = 0usize;
    let mut in_quotes = false;
    let mut escaped = false;
    for (offset, ch) in line.char_indices() {
        if in_quotes {
            match ch {
                _ if escaped => escaped = false,
                '\\' => escaped = true,
                '"' => in_quotes = false,
                _ => {}
            }
            continue;
        }
        match ch {
            '"' => in_quotes = true,
            '(' => depth += 1,
            ')' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    return Some(&line[offset + 1..]);
                }
            }
            _ => {}
        }
    }
    None
}

/// The name at the start of `text` (after its sigil), quoted or not, and the text after it.
pub(crate) fn value_name(text: &str) -> Option<(&str, &str)> {
    if let Some(quoted) = text.strip_prefix('"') {
        let end = quoted.find('"')?;
        return Some((&quoted[..end], &quoted[end + 1..]));
    }
    let end = text
        .find(|ch: char| !(ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '$' | '-')))
        .unwrap_or(text.len());
    Some((&text[..end], &text[end..]))
}

/// The global name at the start of `text` (without its `@` and quotes) and the text after it.
pub(crate) fn global_name(text: &str) -> Option<(&str, &str)> {
    value_name(text.strip_prefix('@')?)
}

/// The text inside the parenthesized list that `text` starts with, and the text after it. A
/// parenthesis inside a quoted name or string is the name's (the text escapes no `"` inside one).
pub(crate) fn parenthesized(text: &str) -> Option<(&str, &str)> {
    let inner = text.strip_prefix('(')?;
    let mut depth = 1usize;
    let mut quoted = false;
    for (index, ch) in inner.char_indices() {
        match ch {
            '"' => quoted = !quoted,
            _ if quoted => {}
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some((&inner[..index], &inner[index + 1..]));
                }
            }
            _ => {}
        }
    }
    None
}
