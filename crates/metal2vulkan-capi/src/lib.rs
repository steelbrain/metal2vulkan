//! The C interface of `metal2vulkan`.
//!
//! Every `#[no_mangle]` function here is one of `include/metal2vulkan.h`, which
//! `scripts/capi-header/header.py --bless` writes from this crate's sources: the functions, the
//! `#[repr(C)]` structures, the enumerations of [`numbers`] and their doc comments. A test holds the
//! two equal, and another compiles the header and compares each structure's size and offsets.
//!
//! # What holds of every function
//!
//! - **Safety.** A caller in C keeps the header's rules: a pointer is `NULL` or points to what its
//!   type says, aligned, for as long as the call lasts; a handle is one the library gave and is not
//!   destroyed yet; a length is the length of what its pointer names; a descriptor is changed by one
//!   thread at a time. Each `unsafe` block rests on one of these and says which. What they do not
//!   cover the function checks: a `NULL`, a `struct_size` of no version, text that is no UTF-8 and a
//!   number that names nothing are answers, not faults.
//! - **Panics** stop at the border ([`border::answer`], [`border::read`]).
//! - **No state.** Nothing is global or thread-local.

mod artifact;
mod border;
mod budget;
mod compute;
mod device;
mod error;
mod extensions;
mod library;
mod numbers;
mod pipeline;
mod render;
mod version;

#[cfg(test)]
mod tests;
