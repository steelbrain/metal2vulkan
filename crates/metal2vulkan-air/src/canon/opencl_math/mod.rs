//! OpenCL C's maths functions that MSL has not ([`OpenClMath`]) as plain arithmetic.
//!
//! Metal links a routine of its own for each; Vulkan has none, and a device's own `exp`, `log` and
//! `pow` answer within bounds that leave some of these far outside OpenCL C's. [`expand`] makes each
//! call a call of a function built here, and inlines it, before SCCP. [`functions`] is their
//! arithmetic, once for every device: `float` additions, subtractions, multiplications and
//! divisions, one square root, and integer operations. Its results are within OpenCL C's bounds
//! (1.2, section 7.4, table 7.2) where the additions and multiplications round as Vulkan has them
//! round; the tests hold each to its bound over a sample of its range. `remainder` and `remquo` are
//! exact, by integer division. OpenCL C states no bound of `lgamma`.

mod emit;
mod functions;
#[cfg(test)]
mod tests;
mod words;

use crate::budget::Meter;
use crate::error::Error;
use crate::intrinsics::{AirIntrinsic, OpenClMath, OpenClMathFn};
use crate::ir::{ArgIdx, Body, Call, FuncId, InstKind, ModuleParts, Value};

use super::inline;
use super::out::Out;
use emit::Emit;
use words::{Machine, Real, Whole};

/// Make each call of an [`OpenClMath`] in the entry `func`'s inlined `body` a call of a function
/// built for its declaration, and inline the result; and whether one of them answers within a
/// bound, not exactly.
pub(super) fn expand(
    body: Body,
    parts: &mut ModuleParts,
    func: FuncId,
    m: &mut Meter,
) -> Result<(Body, bool), Error> {
    let mut rounds = false;
    for inst in body.insts.values() {
        m.tick(1)?;
        rounds |= match inst.kind.air_call() {
            Some((_, AirIntrinsic::OpenClMath(math), _)) => !math.f.is_exact(),
            _ => false,
        };
    }
    let key = |_: &ModuleParts, _: &Body, kind: &InstKind| match kind.air_call()? {
        (decl, AirIntrinsic::OpenClMath(math), _) => Some((math, decl)),
        _ => None,
    };
    let build = |parts: &mut ModuleParts, key, _: &Call, m: &mut Meter| function(parts, key, m);
    let body = inline::inline_built(body, parts, func, key, build, m)?;
    Ok((body, rounds))
}

/// The result of `f`, and what it stores, on `on`, of operands `x` and `y`.
fn answer<M: Machine>(
    on: &M,
    f: OpenClMathFn,
    x: M::Word,
    y: Option<M::Word>,
) -> (M::Word, Option<M::Word>) {
    use OpenClMathFn as F;
    let x = Real { on, v: x };
    let y = y.unwrap_or(x.v);
    let (real, whole) = (Real { on, v: y }, Whole { on, v: y });
    let answer = match f {
        F::Acospi => functions::acospi(x),
        F::Asinpi => functions::asinpi(x),
        F::Atanpi => functions::atanpi(x),
        F::Atan2pi => functions::atan2pi(x, real),
        F::Cbrt => functions::cbrt(x),
        F::Erf => functions::erf(x),
        F::Erfc => functions::erfc(x),
        F::Expm1 => functions::expm1(x),
        F::Hypot => functions::hypot(x, real),
        F::Lgamma => functions::lgamma(x).0,
        F::Log1p => functions::log1p(x),
        F::Logb => functions::logb(x),
        F::Pown => functions::pown(x, whole),
        F::Remainder => functions::remquo(x, real).0,
        F::Rootn => functions::rootn(x, whole),
        F::Tgamma => functions::tgamma(x),
        F::LgammaR | F::Remquo => {
            let (answer, stored) = match f {
                F::LgammaR => functions::lgamma(x),
                _ => functions::remquo(x, real),
            };
            return (answer.v, Some(stored.v));
        }
    };
    (answer.v, None)
}

/// The function of `math` declared by `decl`, whose parameters are the call's operands.
fn function(
    parts: &mut ModuleParts,
    (math, decl): (OpenClMath, FuncId),
    m: &mut Meter,
) -> Result<FuncId, Error> {
    let (_, ty, _, params) = inline::declared(parts, decl)?;
    let arg = |i: usize| Value::Arg(ArgIdx::new(i as u32));
    let mut out = Out::new(parts);
    out.blocks.open(None)?;
    let on = Emit::new(out, m, math.ty.lanes);
    let second = (params.len() > 1).then(|| arg(1));
    let (value, stored) = answer(&on, math.f, arg(0), second);
    let (mut out, m) = on.finish()?;
    if let Some(stored) = stored {
        out.store(stored, arg(params.len() - 1), 4, m)?;
    }
    out.ret(Some(value), m)?;
    out.define("maths", (ty, params.len()), m)
}
