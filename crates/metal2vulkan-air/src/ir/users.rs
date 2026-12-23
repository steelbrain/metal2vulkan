//! Who reads each instruction of a body, as a table indexed by instruction.

use super::{Body, Idx, InstId, Value};
use crate::budget::{vec_bytes, Meter};
use crate::error::Error;

/// The users of each instruction of a body: `list[start[i]..start[i + 1]]` are instruction `i`'s,
/// each listed once per operand naming it, in instruction order.
#[derive(Debug, Default)]
pub struct Users {
    start: Vec<u32>,
    list: Vec<InstId>,
}

impl Users {
    /// The users of every instruction of `body`, counted, then placed. The table's bytes
    /// ([`Users::ledger_bytes`]) stay charged to `m`.
    pub fn of(body: &Body, m: &mut Meter) -> Result<Users, Error> {
        let n = body.insts.len();
        let mut start = Vec::new();
        m.reserve_exact(&mut start, n + 1)?;
        start.resize(n + 1, 0u32);
        for inst in body.insts.values() {
            m.tick(1)?;
            inst.kind.for_each_value(|v| {
                if let Value::Inst(d) = v {
                    if let Some(c) = start.get_mut(d.index() + 1) {
                        *c += 1;
                    }
                }
            });
        }
        let mut total = 0u32;
        for c in &mut start {
            total += *c;
            *c = total;
        }
        let mut list = Vec::new();
        m.reserve_exact(&mut list, total as usize)?;
        list.resize(total as usize, InstId::new(0));
        let mut next = Vec::new();
        m.reserve_exact(&mut next, n)?;
        next.extend(start.iter().copied().take(n));
        for (at, inst) in body.insts.iter() {
            inst.kind.for_each_value(|v| {
                if let Value::Inst(d) = v {
                    if let Some(next) = next.get_mut(d.index()) {
                        if let Some(slot) = list.get_mut(*next as usize) {
                            *slot = at;
                        }
                        *next += 1;
                    }
                }
            });
        }
        m.release(vec_bytes(&next));
        Ok(Users { start, list })
    }

    /// The users of `id`, in instruction order (none for an instruction outside the body).
    pub fn get(&self, id: InstId) -> &[InstId] {
        let at = |k: usize| self.start.get(k).copied().unwrap_or(0) as usize;
        let (lo, hi) = (at(id.index()), at(id.index() + 1));
        self.list.get(lo..hi).unwrap_or(&[])
    }

    /// The bytes the table holds on the ledger.
    pub fn ledger_bytes(&self) -> usize {
        vec_bytes(&self.start) + vec_bytes(&self.list)
    }
}

#[cfg(test)]
mod tests {
    use super::Users;
    use crate::budget::{Budget, Meter};
    use crate::ir::{
        ArgIdx, BinOp, Body, FastMath, Inst, InstId, InstKind, IntFlags, TypeId, Value,
    };

    #[test]
    fn users_are_listed_per_operand_in_instruction_order() {
        let mut m = Meter::new(&Budget::default());
        let mut body = Body::with_capacity(3, 1, &mut m).expect("body");
        let ty = TypeId::new(0);
        let add = |a: Value, b: Value| Inst {
            ty,
            kind: InstKind::BinOp {
                op: BinOp::Add,
                flags: IntFlags::NONE,
                fmf: FastMath::NONE,
                a,
                b,
            },
        };
        let arg = Value::Arg(ArgIdx::new(0));
        let i0 = body.push_inst(add(arg, arg), &mut m).expect("i0");
        let i1 = body
            .push_inst(add(Value::Inst(i0), Value::Inst(i0)), &mut m)
            .expect("i1");
        let i2 = body
            .push_inst(add(Value::Inst(i1), Value::Inst(i0)), &mut m)
            .expect("i2");
        let before = m.ledger();
        let users = Users::of(&body, &mut m).expect("users");
        assert_eq!(users.get(i0), &[i1, i1, i2]);
        assert_eq!(users.get(i1), &[i2]);
        assert!(users.get(i2).is_empty());
        assert!(users.get(InstId::new(7)).is_empty());
        m.release(users.ledger_bytes());
        assert_eq!(m.ledger(), before);
    }
}
