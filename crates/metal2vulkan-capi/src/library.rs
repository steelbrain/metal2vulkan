//! Libraries, their functions and function constants.

use std::ffi::c_void;

use translator::error::Error;
use translator::library::{
    Function, FunctionConstantValue, FunctionConstantValues, FunctionInfo, Library,
};
use translator::metal::DataType;

use crate::border::{
    answer, changed, create, destroy, fill, item, read, seen, slice, M2VString, Sized32,
};
use crate::error::{Fault, M2VError, M2V_NONE};
use crate::numbers::{
    function_stage, library_type, M2VDataType, M2VFunctionStage, M2VLibraryType, M2VStatus,
};

/// A library (`MTLLibrary`): the functions of a metallib or of an AIR module. Immutable: any thread
/// may use it.
pub struct M2VLibrary {
    library: Library,
}

/// A function of a library (`MTLFunction`), which keeps its own module, not the library: either may be
/// destroyed first. Immutable: any thread may use it.
pub struct M2VFunction {
    pub(crate) function: Function,
}

/// The values of function constants (`MTLFunctionConstantValues`). Changed by one thread at a time.
pub struct M2VFunctionConstantValues {
    pub(crate) values: FunctionConstantValues,
}

/// What a library says of one function without reading its code.
///
/// Rust: `library::FunctionInfo`
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2VFunctionInfo {
    pub struct_size: u32,
    pub stage: M2VFunctionStage,
    pub name: M2VString,
    /// The SHA-256 of the function's AIR.
    pub air_hash: [u8; 32],
    /// The function constants it declares (`m2v_library_get_constant`).
    /// Rust: `library::FunctionInfo.constants`
    pub constant_count: usize,
}

// SAFETY: `repr(C)`, the size first; zeros are null text and numbers.
unsafe impl Sized32 for M2VFunctionInfo {}

/// A function constant a function declares (`MTLFunctionConstant`).
///
/// Rust: `library::FunctionConstant`
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2VFunctionConstant {
    pub struct_size: u32,
    /// Its index, `M2V_NONE` where it has none.
    pub index: u32,
    pub name: M2VString,
    /// Its type, `M2VDataTypeNone` where the AIR states none.
    /// Rust: `library::FunctionConstant.ty`
    pub type_: M2VDataType,
}

// SAFETY: `repr(C)`, the size first; zeros are null text and numbers.
unsafe impl Sized32 for M2VFunctionConstant {}

/// Creates a library of the `size` bytes at `bytes`: a metallib, an AIR bitcode module, or one in a
/// bitcode wrapper. The bytes are copied.
///
/// Metal: `newLibraryWithData:error:`
/// Rust: `library::Library::parse`
#[no_mangle]
pub unsafe extern "C" fn m2v_library_create(
    bytes: *const c_void,
    size: usize,
    out: *mut *mut M2VLibrary,
    error: *mut *mut M2VError,
) -> M2VStatus {
    let make = || {
        // SAFETY: `size` bytes, by the header.
        let bytes = unsafe { slice(bytes.cast::<u8>(), size, "bytes") }?;
        Ok(M2VLibrary {
            library: Library::parse(bytes)?,
        })
    };
    // SAFETY: the caller's pointers, by the header.
    unsafe { create(out, error, make) }
}

/// Destroys the library; its functions live on. `NULL` is nothing.
#[no_mangle]
pub unsafe extern "C" fn m2v_library_destroy(library: *mut M2VLibrary) {
    // SAFETY: a library not destroyed yet, by the header.
    unsafe { destroy(library) }
}

/// The library's type; `M2VLibraryTypeOther` of `NULL`.
///
/// Metal: `MTLLibrary.type`
/// Rust: `library::Library::library_type`
#[no_mangle]
pub unsafe extern "C" fn m2v_library_type(library: *const M2VLibrary) -> M2VLibraryType {
    // SAFETY: a library, by the header.
    unsafe {
        read(library, 0, |library| {
            library_type(&library.library.library_type())
        })
    }
}

/// How many functions the library holds.
///
/// Metal: `MTLLibrary.functionNames`
/// Rust: `library::Library::len`
#[no_mangle]
pub unsafe extern "C" fn m2v_library_function_count(library: *const M2VLibrary) -> usize {
    // SAFETY: a library, by the header.
    unsafe { read(library, 0, |library| library.library.len() as usize) }
}

/// Writes what the library says of function `index` at `out`. Its name and hash last as long as the
/// library.
///
/// Rust: `library::Library::functions`
#[no_mangle]
pub unsafe extern "C" fn m2v_library_get_function_info(
    library: *const M2VLibrary,
    index: usize,
    out: *mut M2VFunctionInfo,
) -> M2VStatus {
    let run = || {
        // SAFETY: a library, by the header.
        let library = unsafe { seen(library, "library") }?;
        let info = function_info(library, index)?;
        let info = M2VFunctionInfo {
            struct_size: 0,
            stage: function_stage(&info.stage),
            name: M2VString::of(info.name),
            air_hash: info.air_hash,
            constant_count: info.constants.len(),
        };
        // SAFETY: `out` is the caller's structure, by the header.
        unsafe { fill(out, info, "out") }
    };
    // SAFETY: no error object is asked for.
    unsafe { answer(std::ptr::null_mut(), run) }
}

/// Writes function constant `constant` of function `index` at `out`.
///
/// Metal: `MTLFunction.functionConstantsDictionary`
/// Rust: `library::FunctionInfo.constants`
#[no_mangle]
pub unsafe extern "C" fn m2v_library_get_constant(
    library: *const M2VLibrary,
    index: usize,
    constant: usize,
    out: *mut M2VFunctionConstant,
) -> M2VStatus {
    let run = || {
        // SAFETY: a library, by the header.
        let library = unsafe { seen(library, "library") }?;
        let constant = item(
            function_info(library, index)?.constants,
            constant,
            "constant",
        )?;
        let constant = M2VFunctionConstant {
            struct_size: 0,
            index: constant.index.unwrap_or(M2V_NONE),
            name: M2VString::of(&constant.name),
            type_: constant.ty.map_or(0, DataType::as_raw),
        };
        // SAFETY: `out` is the caller's structure, by the header.
        unsafe { fill(out, constant, "out") }
    };
    // SAFETY: no error object is asked for.
    unsafe { answer(std::ptr::null_mut(), run) }
}

/// Creates the function of `name`.
///
/// Metal: `newFunctionWithName:`
/// Rust: `library::Library::function`
#[no_mangle]
pub unsafe extern "C" fn m2v_library_create_function(
    library: *const M2VLibrary,
    name: M2VString,
    out: *mut *mut M2VFunction,
    error: *mut *mut M2VError,
) -> M2VStatus {
    let make = || {
        // SAFETY: a library and text, by the header.
        let (library, name) = unsafe { (seen(library, "library")?, name.read("name")?) };
        Ok(M2VFunction {
            function: library.library.function(name)?,
        })
    };
    // SAFETY: the caller's pointers, by the header.
    unsafe { create(out, error, make) }
}

/// Creates function `index`, of [`m2v_library_get_function_info`]'s order.
///
/// Rust: `library::Library::function_at`
#[no_mangle]
pub unsafe extern "C" fn m2v_library_create_function_at(
    library: *const M2VLibrary,
    index: usize,
    out: *mut *mut M2VFunction,
    error: *mut *mut M2VError,
) -> M2VStatus {
    let make = || {
        // SAFETY: a library, by the header.
        let library = unsafe { seen(library, "library") }?;
        function_info(library, index)?;
        Ok(M2VFunction {
            function: library.library.function_at(index as u32)?,
        })
    };
    // SAFETY: the caller's pointers, by the header.
    unsafe { create(out, error, make) }
}

/// The function's name, which lasts as long as the function.
///
/// Metal: `MTLFunction.name`
/// Rust: `library::Function::info`
#[no_mangle]
pub unsafe extern "C" fn m2v_function_name(function: *const M2VFunction) -> M2VString {
    let of = |function: &M2VFunction| M2VString::of(function.function.info().name);
    // SAFETY: a function, by the header.
    unsafe { read(function, M2VString::NONE, of) }
}

/// The function's type; `M2VFunctionStageOther` of `NULL`.
///
/// Metal: `MTLFunction.functionType`
/// Rust: `library::Function::info`
#[no_mangle]
pub unsafe extern "C" fn m2v_function_stage(function: *const M2VFunction) -> M2VFunctionStage {
    let of = |function: &M2VFunction| function_stage(&function.function.info().stage);
    // SAFETY: a function, by the header.
    unsafe { read(function, 0, of) }
}

/// Destroys the function; a pipeline made of it lives on. `NULL` is nothing.
#[no_mangle]
pub unsafe extern "C" fn m2v_function_destroy(function: *mut M2VFunction) {
    // SAFETY: a function not destroyed yet, by the header.
    unsafe { destroy(function) }
}

/// Creates an empty set of function constant values.
///
/// Metal: `MTLFunctionConstantValues`
/// Rust: `library::FunctionConstantValues::defaults`
#[no_mangle]
pub unsafe extern "C" fn m2v_function_constant_values_create(
    out: *mut *mut M2VFunctionConstantValues,
) -> M2VStatus {
    let make = || {
        Ok(M2VFunctionConstantValues {
            values: FunctionConstantValues::defaults(),
        })
    };
    // SAFETY: the caller's pointer, by the header; no error object is asked for.
    unsafe { create(out, std::ptr::null_mut(), make) }
}

/// Gives the constant of `index` the `size` bytes at `value`, a value of `type` as Metal has it: a
/// `bool` is one byte, 0 or 1. Whether the bytes fit the type and the type the constant, the compile
/// says.
///
/// Metal: `setConstantValue:type:atIndex:`
/// Rust: `library::FunctionConstantValues::with_index`
#[no_mangle]
pub unsafe extern "C" fn m2v_function_constant_values_set_at_index(
    values: *mut M2VFunctionConstantValues,
    value: *const c_void,
    size: usize,
    type_: M2VDataType,
    index: u32,
    error: *mut *mut M2VError,
) -> M2VStatus {
    let run = || {
        // SAFETY: an object and `size` bytes, by the header.
        let (values, value) = unsafe {
            (
                changed(values, "values")?,
                constant_value(value, size, type_)?,
            )
        };
        values.values.by_index.insert(index, value);
        Ok(())
    };
    // SAFETY: the caller's pointer, by the header.
    unsafe { answer(error, run) }
}

/// Gives the constant of `name` the value at `value`, as [`m2v_function_constant_values_set_at_index`]
/// does one of an index.
///
/// Metal: `setConstantValue:type:withName:`
/// Rust: `library::FunctionConstantValues::with_name`
#[no_mangle]
pub unsafe extern "C" fn m2v_function_constant_values_set_with_name(
    values: *mut M2VFunctionConstantValues,
    value: *const c_void,
    size: usize,
    type_: M2VDataType,
    name: M2VString,
    error: *mut *mut M2VError,
) -> M2VStatus {
    let run = || {
        // SAFETY: an object, `size` bytes and text, by the header.
        let (values, value, name) = unsafe {
            (
                changed(values, "values")?,
                constant_value(value, size, type_)?,
                name.read("name")?,
            )
        };
        values.values.by_name.insert(name.to_owned(), value);
        Ok(())
    };
    // SAFETY: the caller's pointer, by the header.
    unsafe { answer(error, run) }
}

/// Destroys the values; a pipeline made with them lives on. `NULL` is nothing.
#[no_mangle]
pub unsafe extern "C" fn m2v_function_constant_values_destroy(
    values: *mut M2VFunctionConstantValues,
) {
    // SAFETY: an object not destroyed yet, by the header.
    unsafe { destroy(values) }
}

/// What the table of `library` says of function `index`.
fn function_info(library: &M2VLibrary, index: usize) -> Result<FunctionInfo<'_>, Fault> {
    (library.library.functions().nth(index))
        .ok_or_else(|| Fault::argument(format!("function {index} of {}", library.library.len())))
}

/// The value of Metal's type `type_` whose `size` bytes are at `value`.
///
/// # Safety
///
/// `value` is null or names `size` bytes that nothing writes during the call.
unsafe fn constant_value(
    value: *const c_void,
    size: usize,
    type_: M2VDataType,
) -> Result<FunctionConstantValue, Fault> {
    // SAFETY: by the caller.
    let bytes = unsafe { slice(value.cast::<u8>(), size, "value") }?;
    Ok(FunctionConstantValue::new(
        DataType::try_from(type_).map_err(Error::from)?,
        bytes,
    ))
}
