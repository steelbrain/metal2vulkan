//! What the command guard reads of `metal-opt`'s LLVM text: function headers, declarations, the
//! callee of a direct call, and the types they carry.

use crate::air::text::{
    matching_paren, split_top_level, split_top_level_whitespace, strip_comment,
};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum LlType {
    Void,
    Float,
    Half,
    BFloat,
    Int(u32),
    Ptr(u32),
    Vector(Box<LlType>, u32),
    Array(Box<LlType>, u32),
    Struct(Vec<LlType>),
    Named(String),
}

#[derive(Clone, Debug)]
pub(super) struct LlFunction {
    pub(super) name: String,
    pub(super) params: Vec<(String, LlType)>,
}

#[derive(Clone, Debug)]
pub(super) struct LlDeclaration {
    pub(super) name: String,
    pub(super) ret: LlType,
    pub(super) params: Vec<LlType>,
}

pub(super) fn parse_function_header(head: &str) -> Result<LlFunction, String> {
    let at = head
        .find('@')
        .ok_or_else(|| format!("command guard: define without function name: {head}"))?;
    let (name, open) = parse_global_symbol_with_params(head, at, "define")?;
    let close = matching_paren(head, open)
        .ok_or_else(|| format!("command guard: unmatched params in define: {head}"))?;
    parse_return_type(&head["define".len()..at])?;
    let params = parse_params(&head[open + 1..close])?;
    Ok(LlFunction { name, params })
}

pub(super) fn parse_declaration(line: &str) -> Result<LlDeclaration, String> {
    let head = strip_comment(line).trim();
    let at = head
        .find('@')
        .ok_or_else(|| format!("command guard: declare without function name: {head}"))?;
    let (name, open) = parse_global_symbol_with_params(head, at, "declare")?;
    let close = matching_paren(head, open)
        .ok_or_else(|| format!("command guard: unmatched params in declare: {head}"))?;
    let ret = parse_return_type(&head["declare".len()..at])?;
    let params = parse_decl_params(&head[open + 1..close])?;
    Ok(LlDeclaration { name, ret, params })
}

pub(super) fn parse_global_symbol_with_params(
    s: &str,
    at: usize,
    context: &str,
) -> Result<(String, usize), String> {
    let after_at = at + 1;
    if s[after_at..].starts_with('"') {
        let (name, end) = parse_quoted_global_symbol(s, after_at)?;
        let open = s[end..]
            .find('(')
            .map(|p| p + end)
            .ok_or_else(|| format!("command guard: {context} without params: {s}"))?;
        return Ok((name, open));
    }
    let open = s[at..]
        .find('(')
        .map(|p| p + at)
        .ok_or_else(|| format!("command guard: {context} without params: {s}"))?;
    Ok((s[after_at..open].trim_end().to_string(), open))
}

pub(super) fn parse_quoted_global_symbol(s: &str, quote: usize) -> Result<(String, usize), String> {
    let mut out = String::new();
    let mut pos = quote + 1;
    while pos < s.len() {
        let ch = s[pos..]
            .chars()
            .next()
            .ok_or_else(|| format!("command guard: malformed quoted symbol: {s}"))?;
        pos += ch.len_utf8();
        match ch {
            '"' => return Ok((out, pos)),
            '\\' => {
                let hi = s[pos..].chars().next();
                let lo = hi.and_then(|hi| {
                    let next = pos + hi.len_utf8();
                    s[next..].chars().next()
                });
                if let (Some(hi), Some(lo)) = (hi, lo) {
                    if hi.is_ascii_hexdigit() && lo.is_ascii_hexdigit() {
                        pos += hi.len_utf8() + lo.len_utf8();
                        let byte =
                            ((hi.to_digit(16).unwrap() << 4) | lo.to_digit(16).unwrap()) as u8;
                        out.push(byte as char);
                        continue;
                    }
                }
                let escaped = s[pos..].chars().next().ok_or_else(|| {
                    format!("command guard: unterminated quoted symbol escape: {s}")
                })?;
                pos += escaped.len_utf8();
                out.push(escaped);
            }
            _ => out.push(ch),
        }
    }
    Err(format!("command guard: unterminated quoted symbol: {s}"))
}

pub(super) fn parse_decl_params(s: &str) -> Result<Vec<LlType>, String> {
    if s.trim().is_empty() {
        return Ok(vec![]);
    }
    split_top_level(s, ',')
        .into_iter()
        .map(|raw| parse_type_prefix(raw).map(|(ty, _)| ty))
        .collect()
}

pub(super) fn parse_return_type(prefix: &str) -> Result<LlType, String> {
    let toks = split_top_level_whitespace(prefix);
    for i in (0..toks.len()).rev() {
        let candidate = toks[i..].join(" ");
        if let Ok(ty) = parse_type(&candidate) {
            return Ok(ty);
        }
    }
    Err(format!(
        "command guard: could not parse function return type from `{}`",
        prefix.trim()
    ))
}

/// A definition's parameters, named. A `byval(T)` attribute's type is parsed, so a malformed one is
/// refused, and not kept.
pub(super) fn parse_params(s: &str) -> Result<Vec<(String, LlType)>, String> {
    let mut out = Vec::new();
    if s.trim().is_empty() {
        return Ok(out);
    }
    for raw in split_top_level(s, ',') {
        let raw = raw.trim();
        let pct = raw
            .rfind('%')
            .ok_or_else(|| format!("command guard: parameter has no SSA name: {raw}"))?;
        let name = raw[pct..]
            .split_whitespace()
            .next()
            .ok_or_else(|| format!("command guard: malformed parameter name: {raw}"))?
            .to_string();
        let (ty, _) = parse_type_prefix(raw[..pct].trim())?;
        if let Some(byval) = raw.find("byval(") {
            let open = byval + "byval".len();
            let close = matching_paren(raw, open)
                .ok_or_else(|| format!("command guard: unmatched byval type: {raw}"))?;
            parse_type(raw[open + 1..close].trim())?;
        }
        out.push((name, ty));
    }
    Ok(out)
}

pub(super) fn parse_type_prefix(s: &str) -> Result<(LlType, String), String> {
    let toks = split_top_level_whitespace(s);
    for i in (1..=toks.len()).rev() {
        let candidate = toks[..i].join(" ");
        if let Ok(ty) = parse_type(&candidate) {
            return Ok((ty, candidate));
        }
    }
    Err(format!(
        "command guard: could not parse type prefix from `{s}`"
    ))
}

/// The callee of the direct call `s`, `<ret> @callee(<arguments>)`, `None` for a call through a
/// value.
fn parse_call(s: &str) -> Option<String> {
    let at = s.find('@')?;
    let (callee, open) = parse_global_symbol_with_params(s, at, "call").ok()?;
    matching_paren(s, open)?;
    parse_return_type(&s[..at]).ok()?;
    Some(callee)
}

pub(super) fn parse_type(s: &str) -> Result<LlType, String> {
    let s = strip_leading_fast_math_flags(s.trim());
    if s == "void" {
        return Ok(LlType::Void);
    }
    // The operand type of the debug and scope intrinsics, of which the guard reads no value.
    if s == "metadata" {
        return Ok(LlType::Void);
    }
    if s == "float" {
        return Ok(LlType::Float);
    }
    if s == "half" {
        return Ok(LlType::Half);
    }
    if s == "bfloat" {
        return Ok(LlType::BFloat);
    }
    if let Some(bits) = s.strip_prefix('i') {
        if bits.chars().all(|c| c.is_ascii_digit()) {
            return Ok(LlType::Int(
                bits.parse()
                    .map_err(|e| format!("command guard: bad int type {s}: {e}"))?,
            ));
        }
    }
    if let Some(name) = s.strip_prefix('%') {
        // LLVM escapes inside a quoted identifier as `\xx`, never `\"`, so the first closing
        // quote ends the name. Requiring it to end the whole string is what stops the name from
        // swallowing a trailing parameter attribute that is quoted too -- a parameter spelled
        // `%"struct.metal::_atomic" addrspace(1)* nocapture "air-buffer-no-alias"` was read as
        // one named type running from the first quote to the last.
        if let Some(inner) = name
            .strip_prefix('"')
            .and_then(|rest| rest.strip_suffix('"'))
            .filter(|inner| !inner.contains('"'))
        {
            return Ok(LlType::Named(format!("%\"{inner}\"")));
        }
        if !name.is_empty()
            && name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '_')
        {
            return Ok(LlType::Named(format!("%{name}")));
        }
    }
    if s == "ptr" {
        return Ok(LlType::Ptr(0));
    }
    if let Some(rest) = s.strip_prefix("ptr addrspace(") {
        let n = rest
            .strip_suffix(')')
            .ok_or_else(|| format!("command guard: malformed pointer type `{s}`"))?;
        return Ok(LlType::Ptr(n.parse().map_err(|e| {
            format!("command guard: bad addrspace in `{s}`: {e}")
        })?));
    }
    if s.starts_with('<') && s.ends_with('>') {
        let inner = s[1..s.len() - 1].trim();
        if inner.starts_with('{') && inner.ends_with('}') {
            return parse_struct_fields(&inner[1..inner.len() - 1]).map(LlType::Struct);
        }
        let (lanes, elem) = split_vector_type(inner)?;
        return Ok(LlType::Vector(Box::new(parse_type(elem)?), lanes));
    }
    if s.starts_with('{') && s.ends_with('}') {
        return parse_struct_fields(&s[1..s.len() - 1]).map(LlType::Struct);
    }
    if s.starts_with('[') && s.ends_with(']') {
        let inner = s[1..s.len() - 1].trim();
        let (len, elem) = split_vector_type(inner)?;
        return Ok(LlType::Array(Box::new(parse_type(elem)?), len));
    }
    // LLVM's pre-opaque pointer spelling, which is what `xcrun metal -S -emit-llvm` still emits:
    // `T*` and `T addrspace(N)*`. It carries the same information as `ptr`/`ptr addrspace(N)`
    // plus a pointee our pointer model does not keep, so parse the pointee for validation only.
    // Parsing it is what keeps the trailing `*` from being dropped by a caller that backtracks
    // over type prefixes, which would silently hand back the pointee as if it were the type.
    if let Some(pointee) = s.strip_suffix('*') {
        let (pointee, space) = split_trailing_addrspace(pointee.trim_end())?;
        parse_type(pointee)?;
        return Ok(LlType::Ptr(space));
    }
    Err(format!("command guard: unsupported type `{s}`"))
}

/// Split a typed pointer's ` addrspace(N)` suffix off its pointee, defaulting to address space 0.
fn split_trailing_addrspace(s: &str) -> Result<(&str, u32), String> {
    let Some(open) = s.strip_suffix(')').and_then(|s| s.rfind(" addrspace(")) else {
        return Ok((s, 0));
    };
    let digits = &s[open + " addrspace(".len()..s.len() - 1];
    let space = digits
        .parse()
        .map_err(|e| format!("command guard: bad addrspace in `{s}*`: {e}"))?;
    Ok((&s[..open], space))
}

fn strip_leading_fast_math_flags(mut s: &str) -> &str {
    loop {
        let toks = split_top_level_whitespace(s);
        let Some(flag) = toks.first().copied() else {
            return s;
        };
        if !matches!(
            flag,
            "fast" | "nnan" | "ninf" | "nsz" | "arcp" | "contract" | "afn" | "reassoc" | "volatile"
        ) {
            return s;
        }
        s = s[flag.len()..].trim_start();
    }
}

pub(super) fn parse_struct_fields(s: &str) -> Result<Vec<LlType>, String> {
    split_top_level(s, ',')
        .into_iter()
        .map(parse_type)
        .collect::<Result<Vec<_>, _>>()
}

pub(super) fn split_vector_type(s: &str) -> Result<(u32, &str), String> {
    let mut depth = 0i32;
    for (i, c) in s.char_indices() {
        match c {
            '<' | '[' | '{' | '(' => depth += 1,
            '>' | ']' | '}' | ')' => depth -= 1,
            'x' if depth == 0 => {
                let before = s[..i].trim();
                let after = s[i + 1..].trim();
                if before.chars().all(|c| c.is_ascii_digit()) {
                    return Ok((
                        before
                            .parse()
                            .map_err(|e| format!("command guard: bad vector lane count: {e}"))?,
                        after,
                    ));
                }
            }
            _ => {}
        }
    }
    Err(format!("command guard: malformed vector type `<{s}>`"))
}

/// The right-hand side of a `%r = <rhs>` instruction (trimmed), or the whole line if it has no `=`.
pub(super) fn rhs_of(line: &str) -> &str {
    line.split_once('=')
        .map(|(_, rhs)| rhs.trim())
        .unwrap_or(line)
}

/// The callee of a direct `call` line (`tail`, `musttail` and `notail` ones too), `None` for any
/// other line and for an indirect call.
pub(super) fn resolve_call(line: &str) -> Option<String> {
    let rhs = rhs_of(line);
    let opcode = rhs.split_whitespace().next()?;
    let after_opcode = rhs[opcode.len()..].trim_start();
    let after_call = match opcode {
        "call" => after_opcode,
        "tail" | "musttail" | "notail" => after_opcode.strip_prefix("call ")?.trim_start(),
        _ => return None,
    };
    parse_call(after_call)
}

#[cfg(test)]
mod parse_tests {
    //! The type parser's edge cases, and that no mutation of a type panics it.
    use super::*;

    #[test]
    fn parse_type_scalars_and_ints() {
        assert_eq!(parse_type("void").unwrap(), LlType::Void);
        assert_eq!(parse_type("metadata").unwrap(), LlType::Void);
        assert_eq!(parse_type("float").unwrap(), LlType::Float);
        assert_eq!(parse_type("half").unwrap(), LlType::Half);
        assert_eq!(parse_type("bfloat").unwrap(), LlType::BFloat);
        assert_eq!(parse_type("i32").unwrap(), LlType::Int(32));
        assert_eq!(parse_type("i1").unwrap(), LlType::Int(1));
        // fast-math flags are stripped before the type
        assert_eq!(parse_type("nnan ninf float").unwrap(), LlType::Float);
    }

    #[test]
    fn parse_type_pointers() {
        assert_eq!(parse_type("ptr").unwrap(), LlType::Ptr(0));
        assert_eq!(parse_type("ptr addrspace(1)").unwrap(), LlType::Ptr(1));
        assert!(parse_type("ptr addrspace(2").is_err()); // missing ')'
        assert!(parse_type("ptr addrspace(x)").is_err()); // non-numeric
    }

    #[test]
    fn parse_type_typed_pointers() {
        // LLVM's pre-opaque spelling carries the address space on the pointee, and the pointee
        // itself is dropped -- both spellings of one pointer have to land on the same type.
        assert_eq!(parse_type("i32*").unwrap(), LlType::Ptr(0));
        assert_eq!(parse_type("i32 addrspace(1)*").unwrap(), LlType::Ptr(1));
        assert_eq!(parse_type("float addrspace(2)*").unwrap(), LlType::Ptr(2));
        assert_eq!(
            parse_type("<4 x float> addrspace(1)*").unwrap(),
            LlType::Ptr(1)
        );
        assert_eq!(
            parse_type("%struct.Foo addrspace(3)*").unwrap(),
            LlType::Ptr(3)
        );
        assert_eq!(parse_type("i32 addrspace(1)**").unwrap(), LlType::Ptr(0));
        // A pointee that is not a type is still a parse failure, so a stray `*` cannot pass.
        assert!(parse_type("notatype*").is_err());
        assert!(parse_type("i32 addrspace(x)*").is_err());
    }

    #[test]
    fn parse_type_prefix_keeps_the_typed_pointer_star() {
        // The prefix scan tries the longest candidate first, so before `parse_type` understood
        // `i32 addrspace(1)*` it fell through to `i32` and handed back the POINTEE as the type.
        assert_eq!(
            parse_type_prefix(r#"i32 addrspace(1)* nocapture readonly "air-buffer-no-alias""#)
                .unwrap(),
            (LlType::Ptr(1), "i32 addrspace(1)*".into())
        );
        let params = parse_params(r#"i32 addrspace(1)* nocapture %0, i32 %1"#).unwrap();
        assert_eq!(
            params,
            vec![
                ("%0".to_string(), LlType::Ptr(1)),
                ("%1".to_string(), LlType::Int(32)),
            ]
        );
    }

    #[test]
    fn parse_quoted_function_and_call_names() {
        let header = r#"define void @"re::df::pack"(ptr addrspace(1) %out) {"#;
        let function = parse_function_header(header).expect("parse function");
        assert_eq!(function.name, "re::df::pack");
        let declaration = parse_declaration(r#"declare void @"helper::quoted"(ptr addrspace(1))"#)
            .expect("parse declaration");
        assert_eq!(declaration.name, "helper::quoted");
        let call = |line| resolve_call(line);
        let quoted = call(r#"  call void @"helper::quoted"(ptr addrspace(1) %out)"#);
        assert_eq!(quoted.as_deref(), Some("helper::quoted"));
        assert_eq!(call("  %r = fast <4 x float> %86(ptr %0)"), None);
        assert_eq!(call("  %r = call <4 x float> %86(ptr %0)"), None);
    }

    #[test]
    fn parse_type_quoted_name_stops_at_its_own_closing_quote() {
        // A parameter attribute is quoted too, so a name that ran to the LAST quote in the string
        // swallowed the whole tail and produced a `Named` nothing could resolve. It has to stop at
        // the first closing quote and leave the rest to the prefix scan.
        assert!(parse_type(r#"%"struct.metal::_atomic" nocapture "air-buffer-no-alias""#).is_err());
        assert_eq!(
            parse_type_prefix(
                r#"%"struct.metal::_atomic" addrspace(1)* nocapture "air-buffer-no-alias""#
            )
            .unwrap(),
            (
                LlType::Ptr(1),
                r#"%"struct.metal::_atomic" addrspace(1)*"#.into()
            )
        );
    }

    #[test]
    fn parse_type_named_and_quoted() {
        assert_eq!(
            parse_type("%struct.Foo").unwrap(),
            LlType::Named("%struct.Foo".to_string())
        );
        assert_eq!(
            parse_type(r#"%"a.b c""#).unwrap(),
            LlType::Named(r#"%"a.b c""#.to_string())
        );
    }

    #[test]
    fn parse_type_vectors_arrays_structs() {
        assert_eq!(
            parse_type("<4 x float>").unwrap(),
            LlType::Vector(Box::new(LlType::Float), 4)
        );
        // nested vector
        assert_eq!(
            parse_type("<2 x <4 x i8>>").unwrap(),
            LlType::Vector(Box::new(LlType::Vector(Box::new(LlType::Int(8)), 4)), 2)
        );
        assert_eq!(
            parse_type("[3 x i16]").unwrap(),
            LlType::Array(Box::new(LlType::Int(16)), 3)
        );
        assert_eq!(
            parse_type("{ float, i32 }").unwrap(),
            LlType::Struct(vec![LlType::Float, LlType::Int(32)])
        );
        // a vector wrapping a literal struct
        assert_eq!(
            parse_type("<{ i8, i8 }>").unwrap(),
            LlType::Struct(vec![LlType::Int(8), LlType::Int(8)])
        );
    }

    #[test]
    fn parse_type_rejects_garbage() {
        assert!(parse_type("banana").is_err());
        assert!(parse_type("iZ").is_err()); // 'i' then non-digits
        assert!(parse_type("").is_err());
    }

    #[test]
    fn a_mutated_type_never_panics() {
        let seeds = [
            "<4 x float>",
            "ptr addrspace(1)",
            "{ float, i32 }",
            "[3 x i16]",
            "<2 x <4 x i8>>",
            r#"%"a.b" addrspace(2)*"#,
        ];
        // a small fixed alphabet of structurally-interesting bytes
        let alphabet = b"<>[]{}(),% x0123456789ifloat\"";
        for seed in seeds {
            let bytes = seed.as_bytes();
            for pos in 0..bytes.len() {
                for &b in alphabet {
                    // substitution
                    let mut m = bytes.to_vec();
                    m[pos] = b;
                    if let Ok(s) = std::str::from_utf8(&m) {
                        let _ = parse_type(s);
                    }
                    // deletion
                    let mut d = bytes.to_vec();
                    d.remove(pos);
                    if let Ok(s) = std::str::from_utf8(&d) {
                        let _ = parse_type(s);
                    }
                    // insertion
                    let mut ins = bytes.to_vec();
                    ins.insert(pos, b);
                    if let Ok(s) = std::str::from_utf8(&ins) {
                        let _ = parse_type(s);
                    }
                }
            }
        }
    }
}
