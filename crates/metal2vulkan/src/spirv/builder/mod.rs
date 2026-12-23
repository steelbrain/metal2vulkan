//! `ModuleBuilder` / `FunctionBuilder`.
//!
//! Every constructor checks its typing rules and derives result types, so a module built here is
//! well-typed by construction; an ill-formed request is a typed [`BuildError`](super::error::BuildError),
//! never an invalid module.

pub mod constructs;
mod function;
mod module;
pub mod ops;

pub use function::FunctionBuilder;
pub(crate) use module::{mesh_array, MeshArray};
pub use module::{ModuleBuilder, NarrowFmt, QuantizeForm};

#[cfg(test)]
mod tests;
