//! A constant that takes its value from outside the module (`!air.external_initializations`): a
//! function that reads it is refused, the entry's own or a linked one, and one that does not is as
//! any other.

use super::*;
use crate::abi::ExternalInitialization;
use crate::bitcode::Decoded;
use std::sync::Arc;

/// A module of the constant `table`, a `device` pointer listed as given from outside with a null
/// initializer, as Apple's compiler writes one, and of a function `name` whose value is the `i32`
/// `table` points to where it `reads` it and 7 otherwise: a visible function that returns the value
/// where `exported`, else the kernel `k`, which stores it.
fn module(name: &str, reads: bool, exported: bool) -> (Module, AirAbi) {
    let mut m = ModuleBuilder::new();
    let i32t = m.int(32);
    let (void, dev) = (m.void(), m.ptr(AddrSpace::Device));
    let null = m.constant(dev, Const::Null);
    let sym = m.sym("table");
    let table = m.global(Global {
        name: sym,
        value_ty: dev,
        space: AddrSpace::Constant,
        constant: true,
        init: Some(null),
        externally_initialized: true,
        thread_local: false,
        visibility: Default::default(),
        unnamed_addr: Default::default(),
        linkage: Linkage::Internal,
        align: None,
        section: None,
    });
    let ty = if exported {
        m.fn_ty(i32t, &[i32t])
    } else {
        m.fn_ty(void, &[dev])
    };
    let at = m.global_addr(table);
    let seven = m.const_int(i32t, 7);
    let mut f = m.define(name, ty);
    let v = if reads {
        let to = load(&mut f, dev, at);
        load(&mut f, i32t, to)
    } else {
        seven
    };
    if exported {
        f.ret(Some(v));
    } else {
        store(&mut f, v, arg(0));
        f.ret(None);
    }
    let func = f.finish();
    let mut abi = abi(Vec::new(), Vec::new());
    if exported {
        abi.visible_functions = vec![visible(func, name)];
    } else {
        abi.entries = vec![kernel(func, vec![buffer(0, 0)])];
    }
    abi.external_initializations = vec![ExternalInitialization {
        global: table,
        type_name: DiagName::new("int *"),
        name: DiagName::new("table"),
    }];
    (m.finish().unwrap(), abi)
}

/// `made` is the refusal of a read of `table`, at `at`.
fn refused(made: Result<Entry, Error>, at: Location) {
    let u = refusal(made);
    assert_eq!(u.feature, Feature::ExternalInitialization, "{u}");
    assert_eq!(u.symbol, Some(DiagName::new("table")), "{u}");
    assert_eq!(u.location, Some(at), "{u}");
}

#[test]
fn a_kernel_that_reads_it_is_refused_and_one_that_does_not_is_compiled() {
    let made = |reads| {
        let (module, abi) = module("k", reads, false);
        specialize(module, &abi, &request(&[]), &mut meter())
    };
    let list = Some("air.external_initializations");
    refused(
        made(true),
        Location::metadata(Some(DiagName::new("k")), None, list),
    );
    let text = body_text(&made(false).unwrap());
    assert!(text.contains("store i32 7"), "{text}");
}

#[test]
fn a_linked_function_that_reads_it_is_refused_and_one_that_does_not_links() {
    let made = |reads| {
        let (module, abi) = module("f", reads, true);
        let linked = LinkedModule {
            functions: vec![linked_name("f", "f", None)],
            code: Ok(Arc::new(Decoded::of(module, abi))),
        };
        super::super::link_tests::link(&[linked])
    };
    // At the kernel's call of it.
    refused(
        made(true),
        Location::function(DiagName::new("k"), Some(0), Some(0)),
    );
    let text = body_text(&made(false).unwrap());
    assert!(text.contains("store i32 7"), "{text}");
}
