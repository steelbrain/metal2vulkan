//! The border between C and Rust: text, structures with a size, handles, statuses and panics.

use std::ffi::c_char;
use std::mem::{size_of, MaybeUninit};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;

use crate::error::{Fault, M2VError};
use crate::numbers::{M2VStatus, M2V_STATUS_OK};

/// Text: `size` bytes of UTF-8 at `data`, with no NUL behind them.
///
/// Text the library gives lies in the object it was asked of and lasts as long as that object. Text
/// the library takes is read during the call alone. `{NULL, 0}` is the empty text, and where a
/// function says so, none.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2VString {
    pub data: *const c_char,
    pub size: usize,
}

impl M2VString {
    /// No text.
    pub(crate) const NONE: M2VString = M2VString {
        data: ptr::null(),
        size: 0,
    };

    /// `text`, which its owner keeps.
    pub(crate) fn of(text: &str) -> M2VString {
        M2VString {
            data: text.as_ptr().cast(),
            size: text.len(),
        }
    }

    /// The text's Rust form for the length of a call, `what` naming it in the refusal.
    ///
    /// # Safety
    ///
    /// `data` is null or names `size` bytes that nothing writes during `'a`.
    pub(crate) unsafe fn read<'a>(self, what: &str) -> Result<&'a str, Fault> {
        // SAFETY: by the caller, the same bytes.
        let bytes = unsafe { slice(self.data.cast::<u8>(), self.size, what) }?;
        std::str::from_utf8(bytes).map_err(|_| Fault::argument(format!("{what} is not UTF-8")))
    }
}

/// The `count` elements at `data`, none where `count` is 0, whatever `data` is then.
///
/// # Safety
///
/// `data` is null or names `count` elements that nothing writes during `'a`.
pub(crate) unsafe fn slice<'a, T>(
    data: *const T,
    count: usize,
    what: &str,
) -> Result<&'a [T], Fault> {
    if count == 0 {
        return Ok(&[]);
    }
    if data.is_null() {
        return Err(Fault::argument(format!(
            "{what} is NULL, its count is not 0"
        )));
    }
    if count > isize::MAX as usize / size_of::<T>().max(1) {
        return Err(Fault::argument(format!("{what} is longer than memory")));
    }
    // SAFETY: not null and, by the caller, `count` elements; no longer than an allocation can be.
    Ok(unsafe { std::slice::from_raw_parts(data, count) })
}

/// What `pointer` points to, or the refusal that `what` is `NULL`.
///
/// # Safety
///
/// `pointer` is null or points to a `T` that lives and is not written through another pointer
/// during `'a`.
pub(crate) unsafe fn seen<'a, T>(pointer: *const T, what: &str) -> Result<&'a T, Fault> {
    // SAFETY: by the caller.
    unsafe { pointer.as_ref() }.ok_or_else(|| Fault::argument(format!("{what} is NULL")))
}

/// [`seen`] of an object the call changes.
///
/// # Safety
///
/// `pointer` is null or points to a `T` that lives and that nothing else reaches during `'a`.
pub(crate) unsafe fn changed<'a, T>(pointer: *mut T, what: &str) -> Result<&'a mut T, Fault> {
    // SAFETY: by the caller.
    unsafe { pointer.as_mut() }.ok_or_else(|| Fault::argument(format!("{what} is NULL")))
}

/// Runs `run`, whose panic is a [`Fault::Panic`].
fn caught<T>(run: impl FnOnce() -> Result<T, Fault>) -> Result<T, Fault> {
    // What `run` holds is either this call's own or an immutable object; a descriptor a panic left
    // half changed is still one its destroy takes, which is all the header promises of it.
    catch_unwind(AssertUnwindSafe(run)).unwrap_or_else(|payload| {
        let said = (payload.downcast_ref::<&str>().copied())
            .or_else(|| payload.downcast_ref::<String>().map(String::as_str));
        Err(Fault::Panic(said.unwrap_or("a panic").to_owned()))
    })
}

/// The status of `run`, and where that is no success and `error` is not null, an error object at
/// `error`.
///
/// # Safety
///
/// `error` is null or points to a pointer the call may write.
pub(crate) unsafe fn answer(
    error: *mut *mut M2VError,
    run: impl FnOnce() -> Result<(), Fault>,
) -> M2VStatus {
    let Err(fault) = caught(run) else {
        return M2V_STATUS_OK;
    };
    let status = fault.status();
    if !error.is_null() {
        // SAFETY: not null and, by the caller, writable.
        unsafe { error.write(Box::into_raw(Box::new(M2VError::of(fault)))) };
    }
    status
}

/// [`answer`] of a call that makes an object: `make`'s at `out`, which a failure leaves as it was.
///
/// # Safety
///
/// `out` is null or points to a pointer the call may write, and `error` is as [`answer`]'s.
pub(crate) unsafe fn create<T>(
    out: *mut *mut T,
    error: *mut *mut M2VError,
    make: impl FnOnce() -> Result<T, Fault>,
) -> M2VStatus {
    let run = || {
        if out.is_null() {
            return Err(Fault::argument("out is NULL"));
        }
        let made = Box::into_raw(Box::new(make()?));
        // SAFETY: not null and, by the caller, writable.
        unsafe { out.write(made) };
        Ok(())
    };
    // SAFETY: by the caller.
    unsafe { answer(error, run) }
}

/// What `of` says of the object at `pointer`, and `none` of a null pointer and of a panic.
///
/// # Safety
///
/// As [`seen`]'s.
pub(crate) unsafe fn read<'a, T: 'a, R>(
    pointer: *const T,
    none: R,
    of: impl FnOnce(&'a T) -> R,
) -> R {
    // SAFETY: by the caller.
    let Some(object) = (unsafe { pointer.as_ref() }) else {
        return none;
    };
    caught(|| Ok(of(object))).unwrap_or(none)
}

/// Destroys an object [`create`] made; a null pointer is nothing.
///
/// # Safety
///
/// `object` is null or a pointer [`create`] gave that is not destroyed yet.
pub(crate) unsafe fn destroy<T>(object: *mut T) {
    if !object.is_null() {
        // SAFETY: by the caller, `create`'s own box, which nothing uses after this.
        let object = unsafe { Box::from_raw(object) };
        // A panic in a drop has no one to tell.
        drop(caught(|| {
            drop(object);
            Ok(())
        }));
    }
}

/// A structure whose first member, `uint32_t struct_size`, the caller sets to the size it knows.
///
/// # Safety
///
/// The type is `#[repr(C)]`, its first member is the `u32` size, and all zeros and any bytes a
/// shorter version leaves as zeros are a value of it.
pub(crate) unsafe trait Sized32: Copy {
    /// The size of the structure's first version, which every caller's is at least.
    const LEAST: usize = size_of::<Self>();
}

/// The size the caller states at `pointer`, checked.
///
/// # Safety
///
/// `pointer` is null or points to the first member of a `T` of some version.
unsafe fn stated<T: Sized32>(pointer: *const T, what: &str) -> Result<usize, Fault> {
    if pointer.is_null() {
        return Err(Fault::argument(format!("{what} is NULL")));
    }
    // SAFETY: not null and, by the caller and by `Sized32`, a `u32`.
    let size = unsafe { pointer.cast::<u32>().read() } as usize;
    if size < T::LEAST {
        return Err(Fault::argument(format!(
            "{what}'s struct_size is {size}, below {}: set it to sizeof",
            T::LEAST
        )));
    }
    Ok(size)
}

/// Writes `value` at `out` as far as the caller's `struct_size` reaches, which it keeps; what a
/// newer caller has past it is zeros.
///
/// # Safety
///
/// `out` is null or points to `struct_size` bytes the call may write.
pub(crate) unsafe fn fill<T: Sized32>(out: *mut T, value: T, what: &str) -> Result<(), Fault> {
    // SAFETY: by the caller.
    let size = unsafe { stated(out.cast_const(), what) }?;
    let value = MaybeUninit::new(value);
    let known = size.min(size_of::<T>());
    // SAFETY: `known` bytes lie in `value`, and `size`, at least as many, at `out` by the caller;
    // the copy keeps the caller's size, which it writes last. Bytes of padding are copied as they
    // are, undefined, which a `MaybeUninit` may be.
    unsafe {
        ptr::copy_nonoverlapping(
            value.as_ptr().cast::<MaybeUninit<u8>>(),
            out.cast::<MaybeUninit<u8>>(),
            known,
        );
        ptr::write_bytes(out.cast::<u8>().add(known), 0, size - known);
        out.cast::<u32>().write(size as u32);
    }
    Ok(())
}

/// The structure at `pointer`, its members past the caller's `struct_size` zeros.
///
/// # Safety
///
/// `pointer` is null or points to `struct_size` bytes of a `T` of some version.
pub(crate) unsafe fn take<T: Sized32>(pointer: *const T, what: &str) -> Result<T, Fault> {
    // SAFETY: by the caller.
    let size = unsafe { stated(pointer, what) }?;
    let known = size.min(size_of::<T>());
    // SAFETY: by the caller, `size` bytes, of which these are the last.
    let past = unsafe { slice(pointer.cast::<u8>().add(known), size - known, what) }?;
    if past.iter().any(|byte| *byte != 0) {
        return Err(Fault::argument(format!(
            "{what} sets a member this library, {}, does not know",
            env!("CARGO_PKG_VERSION")
        )));
    }
    let mut value = MaybeUninit::<T>::zeroed();
    // SAFETY: `known` bytes lie at `pointer` by the caller and in `value`; by `Sized32` the zeros
    // behind them are a value's.
    unsafe {
        ptr::copy_nonoverlapping(
            pointer.cast::<MaybeUninit<u8>>(),
            value.as_mut_ptr().cast::<MaybeUninit<u8>>(),
            known,
        );
        Ok(value.assume_init())
    }
}

/// The element `index` of `items`, or the refusal that there is none.
pub(crate) fn item<'a, T>(items: &'a [T], index: usize, what: &str) -> Result<&'a T, Fault> {
    items
        .get(index)
        .ok_or_else(|| Fault::argument(format!("{what} {index} of {}", items.len())))
}
