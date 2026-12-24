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
    /// The strings, one after another in id order.
    bytes: Vec<u8>,
    /// Where each string ends; it starts where the one before it ends.
    ends: Arena<Sym, usize>,
    index: Index<Sym>,
}

impl Strings {
    fn get(&self, sym: Sym) -> Option<&[u8]> {
        let end = *self.ends.get(sym)?;
        let before = sym.raw().checked_sub(1).map(Sym::new);
        let start = before.and_then(|s| self.ends.get(s)).map_or(0, |&end| end);
        self.bytes.get(start..end)
    }

    /// The symbol of `bytes`, whose tag is `tag`, if they are interned.
    fn find(&self, tag: u32, bytes: &[u8]) -> Option<Sym> {
        self.index.find(tag, |sym| self.get(sym) == Some(bytes))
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
        let table = Arc::make_mut(&mut self.0);
        meter.grow(&mut table.bytes, bytes.len())?;
        table.bytes.extend_from_slice(bytes);
        let sym = table.ends.push(table.bytes.len(), meter)?;
        table.index.insert(tag, sym, meter)?;
        Ok(sym)
    }

    /// Intern the string a record spells one byte to an operand, or `None` where an operand is no
    /// byte. The bytes are read into the table's own store, and leave it if they are interned.
    pub(crate) fn intern_ops(
        &mut self,
        ops: &[u64],
        meter: &mut Meter,
    ) -> Result<Option<Sym>, Error> {
        let table = Arc::make_mut(&mut self.0);
        let start = table.bytes.len();
        meter.grow(&mut table.bytes, ops.len())?;
        let read = ops.iter().map_while(|&op| u8::try_from(op).ok());
        table.bytes.extend(read);
        let bytes = table.bytes.get(start..).unwrap_or(&[]);
        if bytes.len() != ops.len() {
            table.bytes.truncate(start);
            return Ok(None);
        }
        let tag = tag(bytes);
        if let Some(sym) = table.find(tag, bytes) {
            table.bytes.truncate(start);
            return Ok(Some(sym));
        }
        let sym = table.ends.push(table.bytes.len(), meter)?;
        table.index.insert(tag, sym, meter)?;
        Ok(Some(sym))
    }

    /// The bytes of `sym`.
    pub fn get(&self, sym: Sym) -> Option<&[u8]> {
        self.0.get(sym)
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
        self.0.ends.contains(sym)
    }

    /// The number of interned strings.
    pub(crate) fn len(&self) -> usize {
        self.0.ends.len()
    }
}
