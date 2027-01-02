//! What a translation may spend: budgets and cancel tokens.

use std::time::{Duration, Instant};

use translator::{Budget, CancelToken};

use crate::border::{create, destroy, read, take, Sized32};
use crate::error::Fault;
use crate::numbers::M2VStatus;

/// Ends a translation from another thread. Any thread may use it, while a translation runs under it
/// too.
pub struct M2VCancelToken {
    token: CancelToken,
}

/// What a translation may spend. Where a function takes one, `NULL` is the same as all zeros.
///
/// Rust: `Budget`
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2VBudget {
    pub struct_size: u32,
    /// Nanoseconds from the call's start, past which it fails with `M2VStatusBudget`: 0 for the
    /// standard, 20 seconds, and `UINT64_MAX` for none.
    /// Rust: `Budget.deadline`
    pub nanoseconds: u64,
    /// Ends the call with `M2VStatusCancelled` once it is cancelled. May be `NULL`.
    pub cancel: *const M2VCancelToken,
}

// SAFETY: `repr(C)`, the size first; zeros are a number and a null pointer.
unsafe impl Sized32 for M2VBudget {}

/// Creates a cancel token.
///
/// Rust: `CancelToken::new`
#[no_mangle]
pub unsafe extern "C" fn m2v_cancel_token_create(out: *mut *mut M2VCancelToken) -> M2VStatus {
    // SAFETY: the caller's pointer, by the header; no error object is asked for.
    unsafe {
        create(out, std::ptr::null_mut(), || {
            Ok(M2VCancelToken {
                token: CancelToken::new(),
            })
        })
    }
}

/// Cancels every call that runs under the token, now and later. `NULL` is nothing.
///
/// Rust: `CancelToken::cancel`
#[no_mangle]
pub unsafe extern "C" fn m2v_cancel_token_cancel(token: *const M2VCancelToken) {
    // SAFETY: a token, by the header.
    unsafe { read(token, (), |token| token.token.cancel()) }
}

/// Whether the token is cancelled.
///
/// Rust: `CancelToken::is_cancelled`
#[no_mangle]
pub unsafe extern "C" fn m2v_cancel_token_is_cancelled(token: *const M2VCancelToken) -> bool {
    // SAFETY: a token, by the header.
    unsafe { read(token, false, |token| token.token.is_cancelled()) }
}

/// Destroys the token; a call that runs under it goes on, and nothing can cancel it any more. `NULL`
/// is nothing.
#[no_mangle]
pub unsafe extern "C" fn m2v_cancel_token_destroy(token: *mut M2VCancelToken) {
    // SAFETY: a token not destroyed yet, by the header.
    unsafe { destroy(token) }
}

/// The budget at `budget`, the standard one of a null pointer.
///
/// # Safety
///
/// `budget` is null or a caller's structure, its token null or alive.
pub(crate) unsafe fn budget_of(budget: *const M2VBudget) -> Result<Budget, Fault> {
    let mut of = Budget::standard();
    if budget.is_null() {
        return Ok(of);
    }
    // SAFETY: by the caller.
    let budget = unsafe { take(budget, "budget") }?;
    match budget.nanoseconds {
        0 => {}
        u64::MAX => of.deadline = None,
        // A time the clock cannot hold is none.
        time => of.deadline = Instant::now().checked_add(Duration::from_nanos(time)),
    }
    // SAFETY: by the caller.
    of.cancel = unsafe { budget.cancel.as_ref() }.map(|token| token.token.clone());
    Ok(of)
}
