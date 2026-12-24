//! The module's interned byte strings: symbol names and metadata strings.

use std::sync::Arc;

use super::id::{Arena, Sym};
use super::intern::{tag, Index};
use crate::budget::Meter;
use crate::error::Error;

/// Interned byte strings. Equal bytes intern to the same [`Sym`]; ids follow first-intern order. A
/// copy shares its strings until one of the two interns a new one.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Symbols(Arc<Strings>);

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Strings {
    strings: Arena<Sym, Box<[u8]>>,
    index: Index<Sym>,
}

impl Strings {
    /// The symbol of `bytes`, whose tag is `tag`, if they are interned.
    fn find(&self, tag: u32, bytes: &[u8]) -> Option<Sym> {
        let held = |sym| self.strings.get(sym).is_some_and(|b| **b == *bytes);
        self.index.find(tag, held)
    }
}

impl Symbols {
    /// An empty table.
    pub fn new() -> Symbols {
        Symbols::default()
    }

    /// Intern `bytes`, charging the meter for a new entry.
    pub fn intern(&mut self, bytes: &[u8], meter: &mut Meter) -> Result<Sym, Error> {
        let tag = tag(bytes);
        if let Some(sym) = self.0.find(tag, bytes) {
            return Ok(sym);
        }
        meter.charge(bytes.len())?;
        let table = Arc::make_mut(&mut self.0);
        let sym = table.strings.push(bytes.into(), meter)?;
        table.index.insert(tag, sym, meter)?;
        Ok(sym)
    }

    /// The bytes of `sym`.
    pub fn get(&self, sym: Sym) -> Option<&[u8]> {
        self.0.strings.get(sym).map(|b| &**b)
    }

    /// The bytes of `sym` as UTF-8, if they are.
    pub fn as_str(&self, sym: Sym) -> Option<&str> {
        self.get(sym).and_then(|b| std::str::from_utf8(b).ok())
    }

    /// The symbol already interned for `bytes`, if any.
    pub fn lookup(&self, bytes: &[u8]) -> Option<Sym> {
        self.0.find(tag(bytes), bytes)
    }

    /// Whether `sym` is in range.
    pub fn contains(&self, sym: Sym) -> bool {
        self.0.strings.contains(sym)
    }

    /// The number of interned strings.
    pub(crate) fn len(&self) -> usize {
        self.0.strings.len()
    }
}
