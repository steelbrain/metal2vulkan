//! A consumer-requested replacement for `OpQuantizeToF16` on devices whose Vulkan compiler
//! corrupts the host heap while lowering that instruction. `DeviceOptions::no_quantize_to_f16`
//! selects it; no device is keyed on here and the default path is unchanged.
//!
//! Metal's `half` is IEEE binary16 with round-to-nearest-even, but a module emitted for a device
//! without `shaderFloat16` carries `OpQuantizeToF16` to round a 32-bit float to the nearest value
//! representable by a half while keeping the 32-bit type. Replacing it with `OpCopyObject` would
//! leave `half` arithmetic at full float precision; emitting 16-bit types instead would require
//! `Float16` capabilities and change the module's interface. This expands each `OpQuantizeToF16`
//! into integer bit operations with the same value, using only 32-bit integer instructions and
//! types already legal in the module's SPIR-V version:
//!
//! `u = bitcast(x); sign = u & 0x80000000; a = u & 0x7fffffff;`
//! `r = a + 0xfff + ((a >> 13) & 1); rb = r & 0xffffe000;`
//! `value = (a < 0x38800000) ? sign : (rb >= 0x47800000) ? sign | 0x7f800000 : rb | sign;`
//! `result = (a >= 0x7f800000) ? u : value;`
//!
//! Values below the smallest normal half (`2^-14`) flush to the zero of their sign, which Vulkan
//! allows for `OpQuantizeToF16`; NaN and infinity keep their original bits. The transformed words
//! are held by [`Words`] for the lifetime of `vkCreateShaderModule`.

use std::borrow::Cow;
use std::collections::HashMap;

const MAGIC: u32 = 0x0723_0203;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_VECTOR: u16 = 23;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_FUNCTION: u16 = 54;
const OP_BITCAST: u16 = 124;
const OP_IADD: u16 = 128;
const OP_QUANTIZE_TO_F16: u16 = 116;
const OP_ULESS_THAN: u16 = 176;
const OP_ULESS_THAN_EQUAL: u16 = 178;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_AND: u16 = 199;
const OP_SELECT: u16 = 169;

const CONSTANTS: &[(&str, u32)] = &[
    ("SIGN", 0x8000_0000),
    ("ABS", 0x7FFF_FFFF),
    ("MIN", 0x3880_0000),  // 2^-14, smallest normal half
    ("INF", 0x7F80_0000),
    ("OVER", 0x4780_0000),  // 65536: a rounded overflow becomes Inf
    ("K13", 13),
    ("FFF", 0xFFF),
    ("NOT13", 0xFFFF_E000),
    ("ONE", 1),
];

fn inst(op: u16, ops: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(ops.len() + 1);
    out.push((((ops.len() + 1) as u32) << 16) | u32::from(op));
    out.extend_from_slice(ops);
    out
}

struct Alloc {
    next: u32,
    decls: Vec<Vec<u32>>,
}

impl Alloc {
    fn new(bound: u32) -> Self {
        Self { next: bound, decls: Vec::new() }
    }
    fn id(&mut self) -> u32 {
        let id = self.next;
        self.next += 1;
        id
    }
    fn declare_type(&mut self, op: u16, ops: &[u32]) -> u32 {
        let id = self.id();
        let mut ins = vec![id];
        ins.extend_from_slice(ops);
        self.decls.push(inst(op, &ins));
        id
    }
    fn declare_const(&mut self, ty: u32, val: u32) -> u32 {
        let id = self.id();
        self.decls.push(inst(OP_CONSTANT, &[ty, id, val]));
        id
    }
}

fn emit_bin(seq: &mut Vec<Vec<u32>>, alloc: &mut Alloc, op: u16, ty: u32, a: u32, b: u32) -> u32 {
    let id = alloc.id();
    seq.push(inst(op, &[ty, id, a, b]));
    id
}

fn emit_ternary(seq: &mut Vec<Vec<u32>>, alloc: &mut Alloc, op: u16, ty: u32, a: u32, b: u32, c: u32) -> u32 {
    let id = alloc.id();
    seq.push(inst(op, &[ty, id, a, b, c]));
    id
}

struct Ctx {
    alloc: Alloc,
    uint_id: u32,
    bool_id: u32,
    const_scalar: HashMap<&'static str, u32>,
    vec_uint: HashMap<u32, u32>,
    vec_bool: HashMap<u32, u32>,
    vec_const: HashMap<(u32, u32, u32), u32>,
    vec_cache: HashMap<u32, (u32, u32, HashMap<&'static str, u32>)>,
    result_types: HashMap<u32, Vec<u32>>,
}

impl Ctx {
    fn vec_types(&mut self, len_n: u32) -> (u32, u32, HashMap<&'static str, u32>) {
        if let Some(entry) = self.vec_cache.get(&len_n) {
            return entry.clone();
        }
        let uint_id = self.uint_id;
        let bool_id = self.bool_id;
        let u = match self.vec_uint.get(&len_n) {
            Some(&id) => id,
            None => {
                let id = self.alloc.declare_type(OP_TYPE_VECTOR, &[uint_id, len_n]);
                self.vec_uint.insert(len_n, id);
                id
            }
        };
        let b = match self.vec_bool.get(&len_n) {
            Some(&id) => id,
            None => {
                let id = self.alloc.declare_type(OP_TYPE_VECTOR, &[bool_id, len_n]);
                self.vec_bool.insert(len_n, id);
                id
            }
        };
        let mut consts = HashMap::new();
        for &(name, _) in CONSTANTS {
            let sc = self.const_scalar[name];
            let id = match self.vec_const.get(&(len_n, u, sc)) {
                Some(&id) => id,
                None => {
                    let id = self.alloc.id();
                    let mut ops = vec![u, id];
                    ops.extend(std::iter::repeat_n(sc, len_n as usize));
                    self.alloc.decls.push(inst(OP_CONSTANT_COMPOSITE, &ops));
                    self.vec_const.insert((len_n, u, sc), id);
                    id
                }
            };
            consts.insert(name, id);
        }
        let entry = (u, b, consts);
        self.vec_cache.insert(len_n, entry.clone());
        entry
    }
}

fn parse(words: &[u32]) -> Option<Vec<Vec<u32>>> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let len = (words[i] >> 16) as usize;
        if len == 0 || i + len > words.len() {
            return None;
        }
        out.push(words[i..i + len].to_vec());
        i += len;
    }
    Some(out)
}

fn apply(words: &[u32]) -> Option<Vec<u32>> {
    if words.first().copied() != Some(MAGIC) {
        return None;
    }
    let body = parse(words)?;
    let mut alloc = Alloc::new(words[3]);

    let mut uint_id = None;
    let mut bool_id = None;
    let mut scalar_const: HashMap<(u32, u32), u32> = HashMap::new();
    let mut vec_uint: HashMap<u32, u32> = HashMap::new();
    let mut vec_bool: HashMap<u32, u32> = HashMap::new();
    let mut vec_const: HashMap<(u32, u32, u32), u32> = HashMap::new();
    let mut result_types: HashMap<u32, Vec<u32>> = HashMap::new();
    for ins in &body {
        let op = (ins[0] & 0xffff) as u16;
        if op == OP_TYPE_INT && ins.len() == 4 && ins[2] == 32 && ins[3] == 0 {
            uint_id = Some(ins[1]);
        } else if op == OP_TYPE_BOOL && ins.len() == 2 {
            bool_id = Some(ins[1]);
        } else if op == OP_CONSTANT && ins.len() == 4 {
            scalar_const.insert((ins[1], ins[3]), ins[2]);
        } else if op == OP_CONSTANT_COMPOSITE && ins.len() >= 4 && ins[3..].iter().all(|&x| x == ins[3]) {
            if let Some(&sc) = scalar_const.get(&(ins[1], ins[3])) {
                vec_const.insert(((ins.len() - 3) as u32, ins[1], sc), ins[2]);
            }
        }
        if ins.len() >= 2 && (OP_TYPE_VOID..=OP_FUNCTION).contains(&op) {
            result_types.insert(ins[1], ins.clone());
        } else if ins.len() >= 3 {
            result_types.insert(ins[2], ins.clone());
        }
    }
    for ins in &body {
        if ((ins[0] & 0xffff) as u16) == OP_TYPE_VECTOR && ins.len() == 4 {
            if uint_id == Some(ins[2]) {
                vec_uint.insert(ins[3], ins[1]);
            } else if bool_id == Some(ins[2]) {
                vec_bool.insert(ins[3], ins[1]);
            }
        }
    }
    let uint_id = uint_id.unwrap_or_else(|| alloc.declare_type(OP_TYPE_INT, &[32, 0]));
    let bool_id = bool_id.unwrap_or_else(|| alloc.declare_type(OP_TYPE_BOOL, &[]));
    let mut const_scalar: HashMap<&'static str, u32> = HashMap::new();
    for &(name, val) in CONSTANTS {
        let id = *scalar_const.entry((uint_id, val)).or_insert_with(|| {
            alloc.declare_const(uint_id, val)
        });
        const_scalar.insert(name, id);
    }
    let mut ctx = Ctx {
        alloc,
        uint_id,
        bool_id,
        const_scalar,
        vec_uint,
        vec_bool,
        vec_const,
        vec_cache: HashMap::new(),
        result_types,
    };

    let mut out_body: Vec<Vec<u32>> = Vec::with_capacity(body.len());
    let mut changed = false;
    for ins in &body {
        let op = (ins[0] & 0xffff) as u16;
        if op == OP_QUANTIZE_TO_F16 && ins.len() == 4 {
            let (ty, result, x) = (ins[1], ins[2], ins[3]);
            let n = ctx.result_types.get(&ty)
                .filter(|d| ((d[0] & 0xffff) as u16) == OP_TYPE_VECTOR && d.len() == 4)
                .map(|d| d[3])
                .unwrap_or(1);
            let (u_ty, b_ty, c) = if n > 1 {
                ctx.vec_types(n)
            } else {
                (ctx.uint_id, ctx.bool_id, ctx.const_scalar.clone())
            };
            let mut seq = Vec::with_capacity(16);
            let u = ctx.alloc.id();
            seq.push(inst(OP_BITCAST, &[u_ty, u, x]));
            let sign = emit_bin(&mut seq, &mut ctx.alloc, OP_BITWISE_AND, u_ty, u, c["SIGN"]);
            let a = emit_bin(&mut seq, &mut ctx.alloc, OP_BITWISE_AND, u_ty, u, c["ABS"]);
            let lsb = emit_bin(&mut seq, &mut ctx.alloc, OP_SHIFT_RIGHT_LOGICAL, u_ty, a, c["K13"]);
            let lsb1 = emit_bin(&mut seq, &mut ctx.alloc, OP_BITWISE_AND, u_ty, lsb, c["ONE"]);
            let bias = emit_bin(&mut seq, &mut ctx.alloc, OP_IADD, u_ty, c["FFF"], lsb1);
            let r = emit_bin(&mut seq, &mut ctx.alloc, OP_IADD, u_ty, a, bias);
            let rb = emit_bin(&mut seq, &mut ctx.alloc, OP_BITWISE_AND, u_ty, r, c["NOT13"]);
            let is_min = emit_bin(&mut seq, &mut ctx.alloc, OP_ULESS_THAN, b_ty, a, c["MIN"]);
            let is_over = emit_bin(&mut seq, &mut ctx.alloc, OP_ULESS_THAN_EQUAL, b_ty, c["OVER"], rb);
            let is_naninf = emit_bin(&mut seq, &mut ctx.alloc, OP_ULESS_THAN_EQUAL, b_ty, c["INF"], a);
            // `a` stripped the sign, so `rb` is magnitude-only; restore it after the magnitude
            // comparisons, or every negative half would turn positive.
            let rb_signed = emit_bin(&mut seq, &mut ctx.alloc, OP_BITWISE_OR, u_ty, rb, sign);
            let zero = emit_ternary(&mut seq, &mut ctx.alloc, OP_SELECT, u_ty, is_min, sign, rb_signed);
            let ov = emit_bin(&mut seq, &mut ctx.alloc, OP_BITWISE_OR, u_ty, sign, c["INF"]);
            let res1 = emit_ternary(&mut seq, &mut ctx.alloc, OP_SELECT, u_ty, is_over, ov, zero);
            let res2 = emit_ternary(&mut seq, &mut ctx.alloc, OP_SELECT, u_ty, is_naninf, u, res1);
            seq.push(inst(OP_BITCAST, &[ty, result, res2]));
            changed = true;
            out_body.extend(seq);
        } else {
            out_body.push(ins.clone());
        }
    }
    if !changed {
        return None;
    }
    let first_fn = out_body.iter().position(|i| ((i[0] & 0xffff) as u16) == OP_FUNCTION).unwrap_or(out_body.len());
    let mut out = Vec::with_capacity(words.len() + ctx.alloc.decls.len() * 8);
    out.extend_from_slice(&words[..5]);
    out[3] = ctx.alloc.next;
    for i in &out_body[..first_fn] {
        out.extend_from_slice(i);
    }
    for i in &ctx.alloc.decls {
        out.extend_from_slice(i);
    }
    for i in &out_body[first_fn..] {
        out.extend_from_slice(i);
    }
    Some(out)
}

/// The SPIR-V words to pass to `vkCreateShaderModule`, with `OpQuantizeToF16` expanded when the
/// consumer asked for it.
pub(crate) struct Words<'a> {
    inner: Cow<'a, [u32]>,
}

impl<'a> Words<'a> {
    pub(crate) fn new(words: &'a [u32], replace: bool) -> Self {
        if replace {
            if let Some(transformed) = apply(words) {
                return Self {
                    inner: Cow::Owned(transformed),
                };
            }
        }
        Self {
            inner: Cow::Borrowed(words),
        }
    }

    pub(crate) fn as_slice(&self) -> &[u32] {
        &self.inner
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round(x: f32) -> f32 {
        let u = x.to_bits();
        let sign = u & 0x8000_0000;
        let a = u & 0x7fff_ffff;
        if a >= 0x7f80_0000 {
            return x;
        }
        let r = a + 0xfff + ((a >> 13) & 1);
        let rb = r & 0xffff_e000;
        let v = if a < 0x3880_0000 {
            sign
        } else if rb >= 0x4780_0000 {
            sign | 0x7f80_0000
        } else {
            rb | sign
        };
        f32::from_bits(v)
    }

    #[test]
    fn half_rounding_keeps_the_sign_and_handles_edges() {
        assert_eq!(round(-1.5).to_bits(), (-1.5f32).to_bits());
        assert_eq!(round(-1.0004883), -1.0);
        assert!(round(-0.00001).is_sign_negative() && round(-0.00001) == 0.0);
        assert!(round(0.00001).is_sign_positive() && round(0.00001) == 0.0);
        assert_eq!(round(-65520.0), f32::NEG_INFINITY);
        assert_eq!(round(65520.0), f32::INFINITY);
        assert!(round(f32::NAN).is_nan());
        assert_eq!(round(-1.0), -1.0);
    }

    #[test]
    fn no_quantize_leaves_words_alone_and_bad_magic_is_ignored() {
        let words = vec![MAGIC, 0x0001_0300, 0, 10, 0];
        assert!(Words::new(&words, false).as_slice() == words.as_slice());
        assert!(apply(&[0, 1, 2]).is_none());
    }
}
