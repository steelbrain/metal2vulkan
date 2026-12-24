//! One wrapper that forwards every [`Side`] call and lets something watch the boundary.
//!
//! Two parts of the suite need to do something **at each call** without changing what the call
//! does: [`crate::validated`] announces the call's name so the parent process can attribute
//! Metal's own output to it, and [`crate::repeat`] notes whether a case draws or works on a
//! texture. Neither wants to reach inside `metal_side::MetalSide` or a runtime's side.
//!
//! So there is **one** forwarding impl, parameterised by what happens at the boundary, and `case.rs`
//! writes it beside [`Side`] from the same list of calls. `Side`'s methods mostly carry a default
//! that answers [`Failure::unavailable`](crate::case::Failure::unavailable), so a forward left out
//! of a list of its own would answer "no such call" where the wrapped side answers fine, and
//! compile.
//!
//! # What the span covers, and what it deliberately does not
//!
//! The span opens on entry to the `Side` method and closes when it returns, so it holds the Metal
//! or Vulkan call plus the side's own handle bookkeeping, and **excludes** building the transcript,
//! reading a fixture, hashing an input and everything else the harness does between calls.
//!
//! The calls the list marks `unwatched` are forwarded without a span, because none is a call to the
//! implementation under test: [`Side::venue`] and `Side::macos_release` answer labels, and
//! [`Side::announced`] drains the notices our own side collected, which Metal has no counterpart
//! for at all.

use crate::case::Side;

/// What happens at a [`Side`] call's boundary.
///
/// `enter` is handed the call's name and answers a span. The span is dropped when the call
/// returns, so a watcher that wants the call's *end* does its work in the span's `Drop`. A span
/// must not borrow the watcher, because the wrapper holds the span across the forwarded call and
/// that call needs the side mutably; a watcher with state shares it through a handle of its own
/// instead.
pub trait Watcher {
    /// What `enter` answers, dropped when the call returns.
    type Span;

    /// `call` is about to be made.
    fn enter(&self, call: &'static str) -> Self::Span;
}

/// `inner`, with `watcher` watching every call it is asked to make. It observes nothing of the
/// answers and changes none of them.
pub struct Watching<S, W> {
    pub(crate) inner: S,
    watcher: W,
}

impl<S: Side, W: Watcher + Default> Watching<S, W> {
    /// `inner`, watched by a watcher that needs no setting up.
    pub fn new(inner: S) -> Self {
        Self {
            inner,
            watcher: W::default(),
        }
    }
}

impl<S: Side, W: Watcher> Watching<S, W> {
    /// `inner`, watched by `watcher`.
    pub fn with(inner: S, watcher: W) -> Self {
        Self { inner, watcher }
    }

    /// The watched side back.
    pub fn into_inner(self) -> S {
        self.inner
    }

    /// Open `call`'s span.
    ///
    /// It takes `&self` and answers a span that borrows nothing of `self`, which is what lets the
    /// caller hold the span across a forwarded call that needs `self.inner` mutably.
    pub(crate) fn watch(&self, call: &'static str) -> W::Span {
        self.watcher.enter(call)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::case::{
        Answer, Bindings, Failure, Handle, ShaderSource, StageInRegion, StageInput, Venue,
    };
    use crate::transcript::Value;
    use metal2vulkan::metal::PixelFormat;
    use std::cell::RefCell;
    use std::rc::Rc;

    /// A shader source no side reads: the stub answers without looking at it.
    fn stub_source() -> ShaderSource<'static> {
        ShaderSource {
            bitcode: &[],
            air_text: "",
            entry: "main",
        }
    }

    /// A side that answers nothing and records which calls it was asked for: enough to prove the
    /// wrapper forwards a call, opens exactly one span for it, and changes neither the answer nor
    /// the order.
    #[derive(Default)]
    struct Stub {
        asked: Vec<&'static str>,
    }

    impl Side for Stub {
        fn venue(&self) -> Venue {
            Venue {
                device: "stub".to_owned(),
                driver: "stub".to_owned(),
                api: "stub".to_owned(),
                lossless_compression: true,
                host: None,
            }
        }

        fn library(&mut self, _source: &ShaderSource<'_>) -> Answer<Handle> {
            self.asked.push("library");
            Ok(Handle(7))
        }

        fn compute_pipeline(&mut self, _library: Handle, _entry: &str) -> Answer<Handle> {
            self.asked.push("compute_pipeline");
            Err(Failure::named("Stub", "nothing here".to_owned()))
        }

        fn compute_pipeline_with_stage_input(
            &mut self,
            _library: Handle,
            _entry: &str,
            _stage_input: &StageInput,
        ) -> Answer<Handle> {
            self.asked.push("compute_pipeline_with_stage_input");
            Ok(Handle(0))
        }

        fn buffer(&mut self, _bytes: &[u8]) -> Answer<Handle> {
            self.asked.push("buffer");
            Ok(Handle(1))
        }

        fn zeroed_buffer(&mut self, _length: usize) -> Answer<Handle> {
            self.asked.push("zeroed_buffer");
            Ok(Handle(2))
        }

        fn texture_2d(
            &mut self,
            _format: PixelFormat,
            _size: [u32; 2],
            _row_pitch: u32,
            _bytes: &[u8],
        ) -> Answer<Handle> {
            self.asked.push("texture_2d");
            Ok(Handle(3))
        }

        fn read_texture(
            &mut self,
            _texture: Handle,
            _size: [u32; 2],
            _row_pitch: u32,
        ) -> Answer<Vec<u8>> {
            self.asked.push("read_texture");
            Ok(Vec::new())
        }

        fn dispatch(
            &mut self,
            _pipeline: Handle,
            _bindings: &Bindings<'_>,
            _threadgroups: [u32; 3],
            _threads: [u32; 3],
        ) -> Answer<Handle> {
            self.asked.push("dispatch");
            Ok(Handle(4))
        }

        fn dispatch_threads(
            &mut self,
            _pipeline: Handle,
            _bindings: &Bindings<'_>,
            _stage_in: &[StageInRegion],
            _grid: [u32; 3],
            _threads: [u32; 3],
        ) -> Answer<Handle> {
            self.asked.push("dispatch_threads");
            Ok(Handle(5))
        }

        fn wait(&mut self, _command_buffer: Handle) -> Answer<Value> {
            self.asked.push("wait");
            Ok(Value::Uint(0))
        }

        fn read_buffer(
            &mut self,
            _buffer: Handle,
            _offset: u64,
            _length: usize,
        ) -> Answer<Vec<u8>> {
            self.asked.push("read_buffer");
            Ok(Vec::new())
        }

        fn announced(&mut self) -> Vec<String> {
            self.asked.push("announced");
            Vec::new()
        }
    }

    /// What a [`Log`] wrote down: a call's span opened, and closed.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Event {
        Opened(&'static str),
        Closed(&'static str),
        /// What a side under it wrote while it was asked.
        Asked,
    }

    /// A watcher that writes down each span's two ends, in order.
    #[derive(Clone, Default)]
    struct Log(Rc<RefCell<Vec<Event>>>);

    /// One call's span in a [`Log`].
    struct Open(Log, &'static str);

    impl Watcher for Log {
        type Span = Open;

        fn enter(&self, call: &'static str) -> Open {
            self.0.borrow_mut().push(Event::Opened(call));
            Open(self.clone(), call)
        }
    }

    impl Drop for Open {
        fn drop(&mut self) {
            self.0 .0.borrow_mut().push(Event::Closed(self.1));
        }
    }

    /// One span per call, named for the call, in the order the calls were made, a refused call's
    /// included, and the answers are the wrapped side's own, including a typed error.
    #[test]
    fn a_span_is_opened_for_each_call_and_the_answer_is_the_sides_own() {
        let log = Log::default();
        let mut side = Watching::with(Stub::default(), log.clone());
        assert_eq!(side.library(&stub_source()), Ok(Handle(7)));
        assert!(side.compute_pipeline(Handle(7), "main").is_err());
        assert_eq!(side.buffer(&[1, 2, 3]), Ok(Handle(1)));
        assert_eq!(side.wait(Handle(0)), Ok(Value::Uint(0)));
        let spans = ["library", "compute_pipeline", "buffer", "wait"]
            .map(|call| [Event::Opened(call), Event::Closed(call)]);
        assert_eq!(*log.0.borrow(), spans.concat());
    }

    /// `venue` and `announced` are forwarded with **no** span, because neither is a call to the
    /// implementation under test.
    #[test]
    fn the_two_calls_that_are_not_the_implementations_open_no_span() {
        let log = Log::default();
        let mut side = Watching::with(Stub::default(), log.clone());
        let _ = side.venue();
        let _ = side.announced();
        assert_eq!(*log.0.borrow(), []);
    }

    /// The span closes when the call returns, not before: what the wrapped side does lies between
    /// its two ends.
    #[test]
    fn a_span_covers_the_call_rather_than_closing_early() {
        /// A side whose one call writes in the log the watcher writes in.
        struct Writes(Log);
        impl Side for Writes {
            fn venue(&self) -> Venue {
                Venue {
                    device: "writes".to_owned(),
                    driver: "writes".to_owned(),
                    api: "writes".to_owned(),
                    lossless_compression: true,
                    host: None,
                }
            }
            fn library(&mut self, _source: &ShaderSource<'_>) -> Answer<Handle> {
                self.0 .0.borrow_mut().push(Event::Asked);
                Ok(Handle(0))
            }
            fn compute_pipeline(&mut self, _library: Handle, _entry: &str) -> Answer<Handle> {
                Err(Failure::unavailable("compute_pipeline"))
            }
            fn compute_pipeline_with_stage_input(
                &mut self,
                _library: Handle,
                _entry: &str,
                _stage_input: &StageInput,
            ) -> Answer<Handle> {
                Err(Failure::unavailable("compute_pipeline_with_stage_input"))
            }
            fn buffer(&mut self, _bytes: &[u8]) -> Answer<Handle> {
                Err(Failure::unavailable("buffer"))
            }
            fn zeroed_buffer(&mut self, _length: usize) -> Answer<Handle> {
                Err(Failure::unavailable("zeroed_buffer"))
            }
            fn texture_2d(
                &mut self,
                _format: PixelFormat,
                _size: [u32; 2],
                _row_pitch: u32,
                _bytes: &[u8],
            ) -> Answer<Handle> {
                Err(Failure::unavailable("texture_2d"))
            }
            fn read_texture(
                &mut self,
                _texture: Handle,
                _size: [u32; 2],
                _row_pitch: u32,
            ) -> Answer<Vec<u8>> {
                Err(Failure::unavailable("read_texture"))
            }
            fn dispatch(
                &mut self,
                _pipeline: Handle,
                _bindings: &Bindings<'_>,
                _threadgroups: [u32; 3],
                _threads: [u32; 3],
            ) -> Answer<Handle> {
                Err(Failure::unavailable("dispatch"))
            }
            fn dispatch_threads(
                &mut self,
                _pipeline: Handle,
                _bindings: &Bindings<'_>,
                _stage_in: &[StageInRegion],
                _grid: [u32; 3],
                _threads: [u32; 3],
            ) -> Answer<Handle> {
                Err(Failure::unavailable("dispatch_threads"))
            }
            fn wait(&mut self, _command_buffer: Handle) -> Answer<Value> {
                Err(Failure::unavailable("wait"))
            }
            fn read_buffer(
                &mut self,
                _buffer: Handle,
                _offset: u64,
                _length: usize,
            ) -> Answer<Vec<u8>> {
                Err(Failure::unavailable("read_buffer"))
            }
            fn announced(&mut self) -> Vec<String> {
                Vec::new()
            }
        }
        let log = Log::default();
        let mut side = Watching::with(Writes(log.clone()), log.clone());
        let _ = side.library(&stub_source());
        assert_eq!(
            *log.0.borrow(),
            [
                Event::Opened("library"),
                Event::Asked,
                Event::Closed("library")
            ]
        );
    }
}
