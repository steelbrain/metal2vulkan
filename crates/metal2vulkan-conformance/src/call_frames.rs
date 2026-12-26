//! How many stack frames the calls of a pipeline's function take below it, counted in the AIR.
//!
//! A pipeline states the frames its stack holds (`maxCallStackDepth`; a render pipeline has one for
//! each stage), and leaves it at one where it states none. A chain past that has no answer Metal
//! gives: it can fault the GPU. So each pipeline whose function calls a visible function, or any
//! function through a pointer, is counted before it is made ([`Pipeline::holds`]): by the tests
//! here for every case that links functions, and by Metal's side as a case runs, which then makes
//! no pipeline and records nothing.
//!
//! What counts is the AIR as compiled: every function called takes a frame, those Metal's compiler
//! would put in line too, and a function of a library without optimization calls helpers the source
//! does not show. A call through a pointer reaches each function of its type whose address the
//! pipeline's libraries take and each one the pipeline links, and is an error where there is none.
//! A function that calls itself, or that others call back, takes a frame for each level its input
//! asks for, which no AIR states: the run says it, or `LEVELS`.
//!
//! Not counted are the functions of a library the suite holds no AIR of ([`UNCOUNTED`]), and a
//! pipeline that makes no such call, whose stack its compiler sizes by itself.

use crate::linked_runs::{Defining, LinkedRun, MadeBy};
use metal2vulkan_air::abi::VisibleTarget;
use metal2vulkan_air::budget::Meter;
use metal2vulkan_air::ir::{
    Callee, Const, ConstId, FuncId, GlobalId, InstKind, Type, TypeId, TypeTable, Value,
};
use metal2vulkan_air::Decoded;
use std::collections::{BTreeMap, BTreeSet};

/// The levels below its first call that the recursion of each entry point goes, by its case's inputs.
const LEVELS: [(&str, u32); 21] = [
    ("lc_descend", 5),
    ("uf_three_deep", 3),
    ("df_alone", 63),
    ("df_by_turns", 127),
    ("df_covers", 7),
    ("df_pixel", 7),
    ("df_pixel_64_deep", 63),
    ("frames_live8", 7),
    ("frames_live32", 7),
    ("frames_nest44", 7),
    ("frames_nest88", 7),
    ("frames_nestv", 7),
    ("frames_w8", 7),
    ("frames_w16", 7),
    ("frames_w32", 7),
    ("frames_w64", 7),
    ("frames_pair", 3),
    ("frames_quad", 3),
    ("frames_s", 2),
    ("frames_t", 0),
    ("frames_u", 2),
];

/// The entry points whose case goes deeper than its pipeline states: functions that call each other
/// by turns, as many times each as `maxCallStackDepth`, so twice as deep in all. Metal answered
/// them, once, and makes them no more: its side refuses them as it does every other such pipeline.
pub const PAST: [&str; 3] = ["df_by_turns", "df_covers", "df_pixel"];

/// The entry points whose calls cannot be counted, and why.
pub const UNCOUNTED: [(&str, &str); 3] = [
    ("stitch_caller", STITCHED),
    ("stitch_caller4", STITCHED),
    ("k_stitched_extra", STITCHED),
];
const STITCHED: &str = "Metal makes the function it calls of a graph, and gives no AIR of it";

/// The AIR of one library.
pub struct Library {
    air: Decoded,
    /// The functions the library takes the address of.
    taken: BTreeSet<FuncId>,
}

impl Library {
    /// The library of `bitcode`.
    pub fn of(bitcode: &[u8]) -> Result<Self, String> {
        let mut meter = Meter::new(&metal2vulkan::Budget::standard());
        let air = metal2vulkan_air::decode(bitcode, &mut meter).map_err(|why| why.to_string())?;
        let mut library = Self {
            air,
            taken: BTreeSet::new(),
        };
        library.taken = library.addresses();
        Ok(library)
    }

    /// Every function whose address an instruction reads, or a constant one reads holds.
    fn addresses(&self) -> BTreeSet<FuncId> {
        let module = &self.air.module;
        let mut next: Vec<ConstId> = Vec::new();
        for (_, function) in module.parts().funcs.iter() {
            for inst in function.body.iter().flat_map(|body| body.insts.values()) {
                inst.kind.for_each_value(|value| {
                    if let Value::Const(id) = value {
                        next.push(id);
                    }
                });
            }
        }
        let (mut taken, mut seen) = (BTreeSet::new(), BTreeSet::new());
        let mut globals: BTreeSet<GlobalId> = BTreeSet::new();
        while let Some(id) = next.pop() {
            if !seen.insert(id) {
                continue;
            }
            match module.consts().get(id).map(|constant| &constant.value) {
                Some(Const::FuncAddr(function)) => {
                    taken.insert(*function);
                }
                Some(Const::GlobalAddr(global)) if globals.insert(*global) => {
                    next.extend(module.global(*global).and_then(|global| global.init));
                }
                Some(value) => next.extend(value.children()),
                None => {}
            }
        }
        taken
    }

    fn name(&self, function: FuncId) -> &str {
        let module = &self.air.module;
        (module.func(function))
            .and_then(|function| module.symbols().as_str(function.name))
            .unwrap_or("?")
    }

    /// The name a call of `function` asks the linker for: a visible function's own, which the module
    /// keeps beside a stand-in, or the function's.
    fn referred(&self, function: FuncId) -> &str {
        let mut refs = self.air.abi.visible_function_refs.iter();
        refs.find(|held| held.target == VisibleTarget::Function(function))
            .and_then(|held| std::str::from_utf8(&held.symbol.0).ok())
            .unwrap_or_else(|| self.name(function))
    }

    /// The function whose address is `value`, where that is a constant.
    fn addressed(&self, value: Value) -> Option<FuncId> {
        let Value::Const(id) = value else { return None };
        match self.air.module.consts().get(id)?.value {
            Const::FuncAddr(function) => Some(function),
            _ => None,
        }
    }

    /// The function this library defines as `name`.
    fn defined(&self, name: &str) -> Option<FuncId> {
        let mut functions = self.air.module.parts().funcs.iter();
        functions
            .find(|(id, function)| function.body.is_some() && self.name(*id) == name)
            .map(|(id, _)| id)
    }

    /// The type of `function`, as every library writes it.
    fn signature(&self, function: FuncId) -> Option<String> {
        let module = &self.air.module;
        (module.func(function)).map(|function| spelled(module.types(), function.ty))
    }

    /// Every function the library defines, which a dynamic library gives whoever loads it.
    pub fn exports(&self) -> Vec<LinkedName<'_>> {
        (self.air.module.parts().funcs.iter())
            .filter(|(_, function)| function.body.is_some())
            .map(|(id, _)| LinkedName::of(Some(self), self.name(id)))
            .collect()
    }
}

/// `ty` without the numbers and names that differ from one library to the next.
fn spelled(types: &TypeTable, ty: TypeId) -> String {
    let Some(of) = types.get(ty) else {
        return "?".to_owned();
    };
    let own = match of {
        Type::Vector { len, .. } => format!("vector{len}"),
        Type::Array { len, .. } => format!("array{len}"),
        Type::Struct { packed, .. } => format!("struct{packed}"),
        Type::OpaqueStruct { .. } => "opaque".to_owned(),
        Type::Function { vararg, .. } => format!("function{vararg}"),
        plain => format!("{plain:?}"),
    };
    let inner: Vec<String> = (of.children().into_iter())
        .map(|child| spelled(types, child))
        .collect();
    format!("{own}({})", inner.join(","))
}

/// A function a pipeline links.
pub struct LinkedName<'a> {
    /// The library that defines it; `None` for one the suite holds no AIR of.
    pub library: Option<&'a Library>,
    /// Its name there.
    pub name: &'a str,
    /// The name a reference calls it by.
    pub called: &'a str,
}

impl<'a> LinkedName<'a> {
    /// `name` of `library`, called by its own name.
    pub fn of(library: Option<&'a Library>, name: &'a str) -> Self {
        Self {
            library,
            name,
            called: name,
        }
    }
}

/// One function of a pipeline, with what the pipeline links for it.
pub struct Pipeline<'a> {
    pub library: &'a Library,
    pub entry: &'a str,
    pub linked: Vec<LinkedName<'a>>,
    /// The levels a recursion goes below its first call, where the run says it.
    pub levels: Option<u32>,
}

/// A function of one of the pipeline's libraries, by their numbers.
type Place = (usize, FuncId);

/// What a function calls, and whether a call of it takes the pipeline's stack.
type Calls = (BTreeSet<Place>, bool);

impl<'a> Pipeline<'a> {
    /// Whether the pipeline of `run` states a stack that holds its calls, and why not: the kernel is
    /// of `caller`, and what it links of `functions`. A run that makes the pipeline alone calls
    /// nothing.
    pub fn run_holds(
        caller: &'a Library,
        functions: &[Option<&'a Library>],
        run: &'a LinkedRun,
    ) -> Result<(), String> {
        match run.threads {
            0 => Ok(()),
            _ => Self::of_run(caller, functions, run).holds(run.stated_call_stack().unwrap_or(1)),
        }
    }

    /// The kernel of a [`LinkedRun`] whose library is `caller` and whose functions' are `functions`.
    fn of_run(
        caller: &'a Library,
        functions: &[Option<&'a Library>],
        run: &'a LinkedRun,
    ) -> Pipeline<'a> {
        let linked = run.functions().map(|linked| LinkedName {
            library: match linked.defining {
                Defining::Caller => Some(caller),
                Defining::Functions => functions.first().copied().flatten(),
                Defining::Another => functions.get(1).copied().flatten(),
            },
            name: linked.name,
            called: match &linked.made {
                MadeBy::Specialized(name, _) => name,
                MadeBy::Name | MadeBy::Constants(_) => linked.name,
            },
        });
        let deepest = |depths: &Vec<u32>| depths.iter().copied().max();
        Pipeline {
            library: caller,
            entry: run.entry,
            linked: linked.collect(),
            levels: (run.recursion.as_ref()).and_then(|recursion| deepest(&recursion.depths)),
        }
    }

    /// Whether a stack of `stated` frames holds the longest chain of calls, and why not.
    pub fn holds(&self, stated: u32) -> Result<(), String> {
        match self.frames()? {
            Some(frames) if frames > stated => Err(format!(
                "{} goes {frames} frames below itself and its pipeline states a stack of {stated}",
                self.entry
            )),
            _ => Ok(()),
        }
    }

    /// The frames of the longest chain of calls, or `None` where the function reaches no call
    /// through a pointer and none of a function the pipeline links.
    pub fn frames(&self) -> Result<Option<u32>, String> {
        if UNCOUNTED.iter().any(|(entry, _)| *entry == self.entry) {
            return Ok(None);
        }
        let mut libraries = vec![self.library];
        for library in self.linked.iter().filter_map(|linked| linked.library) {
            if !libraries.iter().any(|held| std::ptr::eq(*held, library)) {
                libraries.push(library);
            }
        }
        let entry = (self.library.defined(self.entry))
            .ok_or_else(|| format!("no function {} in its library", self.entry))?;
        let mut graph: BTreeMap<Place, BTreeSet<Place>> = BTreeMap::new();
        let (mut next, mut takes) = (vec![(0, entry)], false);
        while let Some(at) = next.pop() {
            if graph.contains_key(&at) {
                continue;
            }
            let (calls, on_stack) = self.calls(&libraries, at)?;
            takes |= on_stack;
            next.extend(calls.iter().copied());
            graph.insert(at, calls);
        }
        if !takes {
            return Ok(None);
        }
        self.longest(&libraries, &graph, (0, entry)).map(Some)
    }

    /// What the function at `at` calls. A function no library here defines is a leaf: one of
    /// Metal's own, or a reference that is not resolved, whose pipeline Metal refuses.
    fn calls(&self, libraries: &[&'a Library], at: Place) -> Result<Calls, String> {
        let library = libraries[at.0];
        let module = &library.air.module;
        let place = |linked: &LinkedName<'a>| -> Result<Place, String> {
            let missing = || format!("{} calls {}, which has no AIR", self.entry, linked.name);
            let library = linked.library.ok_or_else(missing)?;
            let number = libraries
                .iter()
                .position(|held| std::ptr::eq(*held, library));
            Ok((
                number.ok_or_else(missing)?,
                library.defined(linked.name).ok_or_else(missing)?,
            ))
        };
        let (mut calls, mut on_stack) = (BTreeSet::new(), false);
        let body = module
            .func(at.1)
            .and_then(|function| function.body.as_ref());
        for inst in body.iter().flat_map(|body| body.insts.values()) {
            let InstKind::Call(call) = &inst.kind else {
                continue;
            };
            // A call by another type than the function's is one through its address.
            let named = match call.callee {
                Callee::Direct(to) => Some(to),
                Callee::Indirect { callee, .. } => library.addressed(callee),
                _ => None,
            };
            if let Some(to) = named {
                let name = library.referred(to);
                if let Some(linked) = self.linked.iter().find(|linked| linked.called == name) {
                    calls.insert(place(linked)?);
                    on_stack = true;
                } else if module.func(to).is_some_and(|to| to.body.is_some()) {
                    calls.insert((at.0, to));
                }
                continue;
            }
            if let Callee::Indirect { fn_ty, .. } = call.callee {
                let ty = spelled(module.types(), fn_ty);
                let mut reached = BTreeSet::new();
                for (number, held) in libraries.iter().enumerate() {
                    let taken = held.taken.iter().filter(|function| {
                        let body = held.air.module.func(**function);
                        body.is_some_and(|function| function.body.is_some())
                            && held.signature(**function).as_ref() == Some(&ty)
                    });
                    reached.extend(taken.map(|function| (number, *function)));
                }
                for linked in &self.linked {
                    let at = place(linked)?;
                    if libraries[at.0].signature(at.1).as_ref() == Some(&ty) {
                        reached.insert(at);
                    }
                }
                if reached.is_empty() {
                    return Err(format!(
                        "{} calls through a pointer, and no function here has its type",
                        library.name(at.1)
                    ));
                }
                calls.extend(reached);
                on_stack = true;
            }
        }
        Ok((calls, on_stack))
    }

    /// The frames of the longest chain below `entry`. Functions that call one another in a circle
    /// take a frame for the first call and one for each level.
    fn longest(
        &self,
        libraries: &[&Library],
        graph: &BTreeMap<Place, BTreeSet<Place>>,
        entry: Place,
    ) -> Result<u32, String> {
        let reach: BTreeMap<Place, BTreeSet<Place>> = (graph.keys())
            .map(|from| {
                let (mut seen, mut next) = (BTreeSet::new(), vec![*from]);
                while let Some(at) = next.pop() {
                    next.extend((graph[&at].iter()).filter(|to| seen.insert(**to)).copied());
                }
                (*from, seen)
            })
            .collect();
        let circle = |at: Place| -> BTreeSet<Place> {
            let back = reach[&at].iter().filter(|to| reach[*to].contains(&at));
            back.copied().chain([at]).collect()
        };
        // A function's frames are known once those of every one it reaches are, so the ones that
        // reach the fewest come first, and a circle before a function that reaches nothing else.
        let mut order: Vec<Place> = graph.keys().copied().collect();
        order.sort_by_key(|at| (reach[at].len(), !reach[at].contains(at)));
        let mut below: BTreeMap<Place, u32> = BTreeMap::new();
        for at in order {
            if below.contains_key(&at) {
                continue;
            }
            let within = circle(at);
            let levels = match reach[&at].contains(&at) {
                false => 0,
                true => self.levels().ok_or_else(|| {
                    let name = libraries[at.0].name(at.1);
                    format!(
                        "{} recurses in {name}, and nothing says how deep",
                        self.entry
                    )
                })?,
            };
            let out = within.iter().flat_map(|from| &graph[from]);
            let out = out.filter(|to| !within.contains(to));
            let deepest = out.map(|to| 1 + below[to]).max().unwrap_or(0);
            below.extend(within.iter().map(|member| (*member, deepest + levels)));
        }
        Ok(below[&entry])
    }

    /// The levels of the run, or of [`LEVELS`].
    fn levels(&self) -> Option<u32> {
        let listed = LEVELS.iter().find(|(entry, _)| *entry == self.entry);
        self.levels.or(listed.map(|(_, levels)| *levels))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::Fixture;

    fn library(name: &'static str) -> Library {
        let bitcode = Fixture::new(name)
            .bitcode()
            .expect("a fixture that assembles");
        Library::of(&bitcode).unwrap_or_else(|why| panic!("{name}: {why}"))
    }

    fn frames(name: &'static str, entry: &str, linked: &[&str]) -> Result<Option<u32>, String> {
        let library = library(name);
        let linked = (linked.iter()).map(|name| LinkedName::of(Some(&library), name));
        let pipeline = Pipeline {
            library: &library,
            entry,
            linked: linked.collect(),
            levels: None,
        };
        pipeline.frames()
    }

    /// A helper that calls the pointer it is given is a frame of its own, optimized or not.
    #[test]
    fn a_helper_between_a_kernel_and_a_pointer_takes_a_frame() {
        for library in [
            "shader_programs/function_variables",
            "shader_programs/function_variables_unoptimized",
        ] {
            for (entry, want) in [
                ("fv_loop", 1),
                ("fv_passed", 2),
                ("fv_array", 2),
                ("fv_plan", 1),
            ] {
                assert_eq!(
                    frames(library, entry, &[]),
                    Ok(Some(want)),
                    "{library} {entry}"
                );
            }
        }
        // Plain calls alone take none of the stack a pipeline states.
        let plain = frames("shader_programs/function_variables", "fv_two", &[]);
        assert_eq!(plain, Ok(None));
    }

    /// A pointer that no function here can be, and a recursion no run bounds, are errors.
    #[test]
    fn what_cannot_be_counted_is_an_error() {
        let unknown = frames("fpc_chosen_pointers", "fpc_table_store", &[]);
        assert_eq!(
            unknown,
            Ok(Some(1)),
            "the library's own functions have the type"
        );
        let unknown = frames("visible_table_caller", "visible_table_dispatch", &[]);
        assert!(unknown.is_err(), "{unknown:?}");
        let passing = ["fpp_walk", "fpp_inc", "fpp_dbl", "fpp_sq"];
        let unbounded = frames("fpc_passed_pointers", "fpp_walk_dispatch", &passing);
        assert!(unbounded.is_err_and(|why| why.contains("recurses")));
    }

    /// The stages of `shader_programs/deep_frames` that a case draws. The fragment function that goes
    /// 64 deep states as much; the other two go past what they state ([`PAST`]).
    #[test]
    fn a_render_stage_is_counted_as_a_kernel_is() {
        const FRAMES: &str = "shader_programs/deep_frames";
        const EVERY: [&str; 3] = ["df_down", "df_narrow", "df_wide"];
        for (entry, linked, want) in [
            ("df_covers", &EVERY[..], 8),
            ("df_pixel", &EVERY[..], 8),
            ("df_pixel_64_deep", &EVERY[..1], 64),
        ] {
            assert_eq!(frames(FRAMES, entry, linked), Ok(Some(want)), "{entry}");
        }
    }
}
