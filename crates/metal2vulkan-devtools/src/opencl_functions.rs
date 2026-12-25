//! A kernel that calls one function of OpenCL C, in the shape Apple's OpenCL compiler writes it: for
//! thread `i`, each operand is element `i` of a buffer of its own, and the result, and a value the
//! function stores through a private pointer where it has one, element `i` of another. The
//! translator's, the front end's and the runtime's tests and the conformance suite run it.

use std::borrow::Cow;

/// A vector or scalar type of the kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Kind {
    /// The element in LLVM's text: `float`, `i32`, `half`, ...
    element: &'static str,
    /// The element's name in OpenCL C.
    name: &'static str,
    /// The element's bytes.
    size: u32,
    lanes: u32,
}

impl Kind {
    /// `float`, or a vector of `lanes` of it.
    pub const fn float(lanes: u32) -> Kind {
        Kind::of("float", "float", 4, lanes)
    }

    /// `int`, or a vector of `lanes` of it.
    pub const fn int(lanes: u32) -> Kind {
        Kind::of("i32", "int", 4, lanes)
    }

    /// `ushort`, or a vector of `lanes` of it.
    pub const fn ushort(lanes: u32) -> Kind {
        Kind::of("i16", "ushort", 2, lanes)
    }

    /// `uchar`, or a vector of `lanes` of it.
    pub const fn uchar(lanes: u32) -> Kind {
        Kind::of("i8", "uchar", 1, lanes)
    }

    const fn of(element: &'static str, name: &'static str, size: u32, lanes: u32) -> Kind {
        Kind {
            element,
            name,
            size,
            lanes,
        }
    }

    /// The bytes of one value, which is its alignment too: no kernel here has a vector of 3.
    pub const fn bytes(self) -> u32 {
        self.size * self.lanes
    }

    /// Whether the elements are `float`s.
    pub fn is_float(self) -> bool {
        self.element == "float"
    }

    fn llvm(self) -> String {
        match self.lanes {
            1 => self.element.to_owned(),
            n => format!("<{n} x {}>", self.element),
        }
    }

    fn spelled(self) -> String {
        match self.lanes {
            1 => self.name.to_owned(),
            n => format!("{}{n}", self.name),
        }
    }
}

/// One function: its AIR name, its operands' types, its result's, and the type of the value it
/// stores through a private pointer, its last operand.
#[derive(Clone, Debug)]
pub struct Function {
    pub air: Cow<'static, str>,
    pub operands: &'static [Kind],
    pub result: Kind,
    pub stored: Option<Kind>,
}

impl Function {
    /// OpenCL C's maths function `stem` on `float4`s.
    pub fn maths(stem: &str) -> Function {
        const FLOAT: Kind = Kind::float(4);
        const INT: Kind = Kind::int(4);
        let (operands, stored): (&[Kind], Option<Kind>) = match stem {
            "atan2pi" | "hypot" | "remainder" => (&[FLOAT, FLOAT], None),
            "pown" | "rootn" => (&[FLOAT, INT], None),
            "remquo" => (&[FLOAT, FLOAT], Some(INT)),
            "lgamma_r" => (&[FLOAT], Some(INT)),
            _ => (&[FLOAT], None),
        };
        Function {
            air: format!("air.{stem}.v4f32").into(),
            operands,
            result: FLOAT,
            stored,
        }
    }

    /// The kernel's buffers, in order: each operand's, the result's and the stored value's.
    pub fn buffers(&self) -> Vec<Kind> {
        let mut all = self.operands.to_vec();
        all.push(self.result);
        all.extend(self.stored);
        all
    }

    /// The kernel's module, LLVM text; its entry is `__entry_function`. With `typed`, the text
    /// Metal's own assembler reads (`xcrun metal-as`), whose pointers are typed.
    pub fn module(&self, typed: bool) -> String {
        let pointer = |to: Kind, space: u32| match (typed, space) {
            (true, 0) => format!("{}*", to.llvm()),
            (true, space) => format!("{} addrspace({space})*", to.llvm()),
            (false, 0) => "ptr".to_owned(),
            (false, space) => format!("ptr addrspace({space})"),
        };
        let all = self.buffers();
        let list = |of: &dyn Fn(usize, Kind) -> String| {
            let each: Vec<String> = (all.iter().enumerate()).map(|(k, &a)| of(k, a)).collect();
            each.join(", ")
        };
        let parameters = list(&|k, a| format!("{} %a{k}", pointer(a, 1)));
        let types = list(&|_, a| pointer(a, 1));
        let mut out = format!(
            "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\n\
target triple = \"air64_v29-apple-macosx27.0.0\"\n\
define void @__entry_function({parameters}) #0 {{\nentry:\n"
        );
        if let Some(stored) = self.stored {
            let (ty, bytes) = (stored.llvm(), stored.bytes());
            out += &format!("  %s = alloca {ty}, align {bytes}\n");
        }
        out +=
            "  %id = tail call i32 @air.get_global_id.i32(i32 0) #1\n  %i = zext i32 %id to i64\n";
        for (k, &a) in all.iter().enumerate() {
            let (ty, to) = (a.llvm(), pointer(a, 1));
            out += &format!("  %p{k} = getelementptr inbounds {ty}, {to} %a{k}, i64 %i\n");
            if k < self.operands.len() {
                out += &format!("  %x{k} = load {ty}, {to} %p{k}, align {}\n", a.bytes());
            }
        }
        let mut passed: Vec<String> = (self.operands.iter().enumerate())
            .map(|(k, a)| format!("{} %x{k}", a.llvm()))
            .collect();
        let mut declared: Vec<String> = self.operands.iter().map(|a| a.llvm()).collect();
        if let Some(stored) = self.stored {
            passed.push(format!("{} %s", pointer(stored, 0)));
            declared.push(pointer(stored, 0));
        }
        let (result, at) = (self.result, self.operands.len());
        let ty = result.llvm();
        out += &format!(
            "  %r = call {ty} @{}({}) #1\n  store {ty} %r, {} %p{at}, align {}\n",
            self.air,
            passed.join(", "),
            pointer(result, 1),
            result.bytes()
        );
        if let Some(stored) = self.stored {
            let (ty, bytes) = (stored.llvm(), stored.bytes());
            out += &format!(
                "  %v = load {ty}, {} %s, align {bytes}\n  store {ty} %v, {} %p{}, align {bytes}\n",
                pointer(stored, 0),
                pointer(stored, 1),
                at + 1
            );
        }
        let attributes = match self.stored {
            Some(_) => "nounwind willreturn",
            None => "nounwind readnone willreturn",
        };
        let o = 5 + all.len();
        let entry = match typed {
            true => format!("void ({types})*"),
            false => "ptr".to_owned(),
        };
        out += &format!(
            "  ret void\n}}\n\
declare {ty} @{}({}) #1\n\
declare i32 @air.get_global_id.i32(i32) #2\n\
attributes #0 = {{ nounwind }}\n\
attributes #1 = {{ {attributes} }}\n\
attributes #2 = {{ nounwind readnone willreturn }}\n\
!air.kernel = !{{!0}}\n!air.version = !{{!1}}\n!air.language_version = !{{!2}}\n\
!air.compile_options = !{{!{o}, !{}, !{}}}\n\
!0 = !{{{entry} @__entry_function, !3, !4}}\n\
!1 = !{{i32 2, i32 9, i32 0}}\n\
!2 = !{{!\"Metal\", i32 1, i32 1, i32 0}}\n\
!3 = !{{}}\n\
!4 = !{{{}}}\n",
            self.air,
            declared.join(", "),
            o + 1,
            o + 2,
            list(&|k, _| format!("!{}", 5 + k)),
        );
        for (k, &a) in all.iter().enumerate() {
            let access = match k < at {
                true => "read",
                false => "read_write",
            };
            let (bytes, name) = (a.bytes(), a.spelled());
            out += &format!(
                "!{} = !{{i32 {k}, !\"air.buffer\", !\"air.location_index\", i32 {k}, i32 1, !\"air.{access}\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 {bytes}, !\"air.arg_type_align_size\", i32 {bytes}, !\"air.arg_type_name\", !\"{name}\", !\"air.arg_name\", !\"a{k}\"}}\n",
                5 + k
            );
        }
        for (k, option) in ["denorms", "fast_math", "framebuffer_fetch"]
            .iter()
            .enumerate()
        {
            out += &format!("!{} = !{{!\"air.compile.{option}_disable\"}}\n", o + k);
        }
        out
    }
}

/// The elements of each buffer of [`group_copies`].
pub const COPIED: u32 = 128;

/// The elements the kernel of [`group_copies`] copies: into threadgroup memory, then every second
/// into other threadgroup memory, and from the first out again to every third.
pub const COPIES: [u32; 3] = [100, 33, 33];

/// A kernel of one threadgroup, `__entry_function`, that copies elements of `of` with OpenCL C's
/// `async_work_group_copy` and `async_work_group_strided_copy` ([`COPIES`]), waiting for each: from
/// buffer 0 into threadgroup memory, and from there to buffer 1. After the wait of each copy into
/// threadgroup memory, thread `i` stores its element `i + 1` to buffer 2, the second's from element
/// 64 on and modulo its count. `typed` as [`Function::module`] has it.
pub fn group_copies(of: Kind, typed: bool) -> String {
    let ty = of.llvm();
    let (bytes, name) = (of.bytes(), of.spelled());
    let element = match of.is_float() {
        true => "f32",
        false => of.element,
    };
    let mangled = match of.lanes {
        1 => element.to_owned(),
        n => format!("v{n}{element}"),
    };
    let [all, second, out_count] = COPIES;
    let held = format!("[{COPIED} x {ty}]");
    // Pointers: to device and threadgroup elements, to an event, and to a private event.
    let (event_type, d, g, event, events) = match typed {
        true => (
            "%event_t = type opaque\n",
            format!("{ty} addrspace(1)*"),
            format!("{ty} addrspace(3)*"),
            "%event_t addrspace(3)*",
            "%event_t addrspace(3)**",
        ),
        false => (
            "",
            "ptr addrspace(1)".to_owned(),
            "ptr addrspace(3)".to_owned(),
            "ptr addrspace(3)",
            "ptr",
        ),
    };
    let array = |global: &str| match typed {
        true => {
            format!("getelementptr inbounds ({held}, {held} addrspace(3)* {global}, i64 0, i64 0)")
        }
        false => global.to_owned(),
    };
    let (first, other) = (array("@first"), array("@other"));
    let entry = match typed {
        true => format!("void ({d}, {d}, {d})*"),
        false => "ptr".to_owned(),
    };
    let copy = format!("air.async_wg_copy.p3{mangled}.p1{mangled}");
    let strided =
        |to: u32, from: u32| format!("air.async_wg_strided_copy.p{to}{mangled}.p{from}{mangled}");
    let (inward, outward) = (strided(3, 1), strided(1, 3));
    let mut out = format!(
        "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\n\
target triple = \"air64_v29-apple-macosx27.0.0\"\n\
{event_type}\
@first = internal unnamed_addr addrspace(3) global {held} undef, align {bytes}\n\
@other = internal unnamed_addr addrspace(3) global {held} undef, align {bytes}\n\
define void @__entry_function({d} %in, {d} %out, {d} %seen) #0 {{\nentry:\n\
  %e = alloca {event}, align 8\n\
  %id = tail call i32 @air.get_local_id.i32(i32 0) #2\n\
  %i = zext i32 %id to i64\n\
  %n = tail call {event} @air.get_null_wg_event() #1\n\
  %a = tail call {event} @{copy}({g} {first}, {d} %in, i64 {all}, {event} %n) #1\n\
  store {event} %a, {events} %e, align 8\n\
  call void @air.wait_wg_events(i32 1, {events} %e) #1\n"
    );
    let look = |label: &str, from: &str, index: &str, to: &str| {
        format!(
            "  %{label}p = getelementptr inbounds {ty}, {g} {from}, i64 {index}\n\
  %{label}v = load {ty}, {g} %{label}p, align {bytes}\n\
  %{label}q = getelementptr inbounds {ty}, {d} %seen, i64 {to}\n\
  store {ty} %{label}v, {d} %{label}q, align {bytes}\n"
        )
    };
    out += "  %next = add i64 %i, 1\n";
    out += &look("x", &first, "%next", "%i");
    out += &format!(
        "  %b = tail call {event} @{inward}({g} {other}, {d} %in, i64 {second}, i64 2, {event} %n) #1\n\
  store {event} %b, {events} %e, align 8\n\
  call void @air.wait_wg_events(i32 1, {events} %e) #1\n\
  %wrap = urem i64 %next, {second}\n\
  %far = add i64 %i, 64\n"
    );
    out += &look("y", &other, "%wrap", "%far");
    out += &format!(
        "  %c = tail call {event} @{outward}({d} %out, {g} {first}, i64 {out_count}, i64 3, {event} %n) #1\n\
  store {event} %c, {events} %e, align 8\n\
  call void @air.wait_wg_events(i32 1, {events} %e) #1\n\
  ret void\n}}\n\
declare i32 @air.get_local_id.i32(i32) #2\n\
declare {event} @air.get_null_wg_event() #1\n\
declare {event} @{copy}({g}, {d}, i64, {event}) #1\n\
declare {event} @{inward}({g}, {d}, i64, i64, {event}) #1\n\
declare {event} @{outward}({d}, {g}, i64, i64, {event}) #1\n\
declare void @air.wait_wg_events(i32, {events}) #1\n\
attributes #0 = {{ convergent nounwind }}\n\
attributes #1 = {{ convergent nounwind }}\n\
attributes #2 = {{ nounwind readnone willreturn }}\n\
!air.kernel = !{{!0}}\n!air.version = !{{!1}}\n!air.language_version = !{{!2}}\n\
!air.compile_options = !{{!8, !9, !10}}\n\
!0 = !{{{entry} @__entry_function, !3, !4}}\n\
!1 = !{{i32 2, i32 9, i32 0}}\n\
!2 = !{{!\"Metal\", i32 1, i32 1, i32 0}}\n\
!3 = !{{}}\n\
!4 = !{{!5, !6, !7}}\n"
    );
    for (k, (access, name_of)) in [
        ("read", "in"),
        ("read_write", "out"),
        ("read_write", "seen"),
    ]
    .into_iter()
    .enumerate()
    {
        out += &format!(
            "!{} = !{{i32 {k}, !\"air.buffer\", !\"air.location_index\", i32 {k}, i32 1, !\"air.{access}\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 {bytes}, !\"air.arg_type_align_size\", i32 {bytes}, !\"air.arg_type_name\", !\"{name}\", !\"air.arg_name\", !\"{name_of}\"}}\n",
            5 + k
        );
    }
    for (k, option) in ["denorms", "fast_math", "framebuffer_fetch"]
        .iter()
        .enumerate()
    {
        out += &format!("!{} = !{{!\"air.compile.{option}_disable\"}}\n", 8 + k);
    }
    out
}

/// What the buffers of [`group_copies`]' kernel hold after a dispatch of `threads` threads in one
/// threadgroup, at most 64, over `before`.
pub fn group_copied(of: Kind, threads: u32, before: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let size = of.bytes() as usize;
    let mut after = before.to_vec();
    let element = |at: usize| before[0][at * size..][..size].to_vec();
    let mut put = |buffer: usize, at: usize, from: usize| {
        after[buffer][at * size..][..size].copy_from_slice(&element(from));
    };
    for i in 0..threads as usize {
        put(2, i, i + 1);
        put(2, i + 64, (i + 1) % COPIES[1] as usize * 2);
    }
    for i in 0..COPIES[2] as usize {
        put(1, i * 3, i);
    }
    after
}
