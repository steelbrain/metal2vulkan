//! The bicubic filters' sums are plain routines: each states no function control, as the entry
//! does.

use super::{define_line, define_plane};
use crate::spirv::builder::ModuleBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ir::{ExecMode, ExecModel, Type, TypedModule};
use crate::spirv::serialize::serialize;

/// Each `OpFunction`'s function control in `words`, in module order.
fn controls(words: &[u32]) -> Vec<u32> {
    let mut i = 5;
    let mut out = Vec::new();
    while i < words.len() {
        let (len, opcode) = ((words[i] >> 16) as usize, words[i] & 0xFFFF);
        assert!(len > 0 && i + len <= words.len(), "malformed module");
        if opcode == crate::spv::Op::Function as u32 {
            out.push(words[i + 3]);
        }
        i += len;
    }
    out
}

/// Module `b` with a kernel entry that returns at once.
fn with_entry(mut b: ModuleBuilder) -> BResult<TypedModule> {
    let void = b.ty(Type::Void)?;
    let mut f = b.function(void)?;
    f.ret(None)?;
    let main = f.finish()?;
    b.entry(
        ExecModel::GLCompute,
        main,
        vec![ExecMode::LocalSize { x: 1, y: 1, z: 1 }],
    )?;
    b.finalize()
}

/// The bicubic filters' sums beside a kernel entry: each routine and the entry state `None`.
#[test]
fn the_bicubic_routines_state_no_function_control() {
    let mut b = ModuleBuilder::new();
    define_plane(&mut b).expect("plane");
    define_line(&mut b).expect("line");
    let m = with_entry(b).expect("kernel");
    let words = serialize(m).expect("serialized").words;
    let got = controls(&words);
    // 2 routines (the plane's and the line's) and the entry.
    assert!(got.len() >= 3, "{} functions", got.len());
    assert_eq!(got, vec![0; got.len()], "each function's control");
}
