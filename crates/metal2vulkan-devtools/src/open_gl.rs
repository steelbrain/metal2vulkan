//! A module's buffer arguments as Apple's OpenGL front end writes them ([`front_end_buffers`]): the
//! node of each states its place and its access, and `air.buffer_size` 0 whatever the buffer's size
//! is. No type, size, alignment, address space or name stands in it.

/// `text`, a module in LLVM's text form, with the node of every device or constant buffer argument
/// as Apple's OpenGL front end writes it. Threadgroup memory, which that front end passes no
/// function, keeps its node.
///
/// # Panics
///
/// Where the module has no such argument, or one's node does not state its place, its access and
/// its address space.
pub fn front_end_buffers(text: &str) -> String {
    let mut rewritten = 0;
    let mut out = String::with_capacity(text.len());
    for line in text.lines() {
        match line.split_once(", !\"air.buffer\", ") {
            Some((head, node)) if !node.contains("!\"air.address_space\", i32 3") => {
                let node = node.trim_end_matches('}');
                let of = |key: &str, values: usize| {
                    let at = node.find(&format!("!\"air.{key}")).expect(key);
                    let stated: Vec<&str> = node[at..].split(", ").take(1 + values).collect();
                    assert_eq!(stated.len(), 1 + values, "{line}");
                    stated.join(", ")
                };
                of("address_space", 1);
                let (place, access) = (of("location_index", 2), of("read", 0));
                out += &format!(
                    "{head}, !\"air.buffer\", !\"air.buffer_size\", i32 0, {place}, {access}}}"
                );
                rewritten += 1;
            }
            _ => out += line,
        }
        out.push('\n');
    }
    assert!(rewritten > 0, "no buffer argument");
    out
}

#[cfg(test)]
mod tests {
    use super::front_end_buffers;

    #[test]
    fn a_buffer_s_node_keeps_its_place_and_its_access() {
        let text = "!7 = !{i32 1, !\"air.buffer\", !\"air.location_index\", i32 4, i32 1, \
                    !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", \
                    i32 16, !\"air.arg_name\", !\"out\"}\n\
                    !8 = !{i32 2, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, \
                    !\"air.read_write\", !\"air.address_space\", i32 3}\n";
        let kept = text.lines().nth(1).expect("two lines");
        assert_eq!(
            front_end_buffers(text),
            format!(
                "!7 = !{{i32 1, !\"air.buffer\", !\"air.buffer_size\", i32 0, \
                 !\"air.location_index\", i32 4, i32 1, !\"air.read_write\"}}\n{kept}\n"
            )
        );
    }
}
