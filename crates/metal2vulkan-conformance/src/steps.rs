//! One declaration for the steps a case encodes: each kind's fields, the Metal call it makes, and
//! what the call's parameters add to the case's input fingerprint.

use crate::case::Handle;
use crate::compute_pass::PassResource;
use crate::render::{
    BlendColorChannels, DepthBiasValues, LodClamp, ScissorBox, StepResource, TargetSpec,
    ViewportRect,
};
use crate::sparse_mapping::{MappingMode, TileRect};
use crate::values::{StoreAction, VisibilityResultMode};
use metal2vulkan::metal::{
    BarrierScope, CullMode, DepthClipMode, IndexType, PrimitiveType, RenderStages, ResourceUsage,
    TriangleFillMode, Winding,
};

/// What one field of a step adds to its case's input fingerprint: the case's own value, whole, and
/// nothing of a handle, whose number is a side's own.
pub trait Words {
    fn words(&self, out: &mut Vec<u8>);
}

/// A buffer, a texture, a sampler or a heap a step names is fingerprinted by the case through its
/// own contents or descriptor.
impl Words for Handle {
    fn words(&self, _: &mut Vec<u8>) {}
}

/// Whether the call names an object at all is the call's own parameter: a nil is a shape of its
/// own.
impl Words for Option<Handle> {
    fn words(&self, out: &mut Vec<u8>) {
        out.push(u8::from(self.is_some()));
    }
}

/// Which pool the resource came from: a buffer and a texture of the same number are two calls.
impl Words for StepResource {
    fn words(&self, out: &mut Vec<u8>) {
        out.push(self.word());
    }
}

/// A resource of a compute pass writes nothing, its pool included: the recordings are keyed so.
impl Words for PassResource {
    fn words(&self, _: &mut Vec<u8>) {}
}

/// Numbers, by their little-endian bytes.
macro_rules! numbers {
    ($($ty:ty),*) => {$(
        impl Words for $ty {
            fn words(&self, out: &mut Vec<u8>) {
                out.extend(self.to_le_bytes());
            }
        }
    )*};
}
numbers!(u8, u32, u64, i32, f32);

impl Words for usize {
    fn words(&self, out: &mut Vec<u8>) {
        (*self as u64).words(out);
    }
}

impl Words for bool {
    fn words(&self, out: &mut Vec<u8>) {
        out.push(u8::from(*self));
    }
}

/// Metal's enums and option sets, by their raw value.
macro_rules! raw {
    ($($ty:ty),* $(,)?) => {$(
        impl Words for $ty {
            fn words(&self, out: &mut Vec<u8>) {
                self.as_raw().words(out);
            }
        }
    )*};
}
raw!(
    BarrierScope,
    CullMode,
    DepthClipMode,
    IndexType,
    MappingMode,
    PrimitiveType,
    RenderStages,
    ResourceUsage,
    TriangleFillMode,
    Winding,
);

impl Words for VisibilityResultMode {
    fn words(&self, out: &mut Vec<u8>) {
        self.raw().words(out);
    }
}

impl Words for StoreAction {
    fn words(&self, out: &mut Vec<u8>) {
        self.raw().words(out);
    }
}

/// The case's own values that state their words themselves.
macro_rules! own_words {
    ($($ty:ty),* $(,)?) => {$(
        impl Words for $ty {
            fn words(&self, out: &mut Vec<u8>) {
                out.extend(<$ty>::words(self));
            }
        }
    )*};
}
own_words!(
    BlendColorChannels,
    DepthBiasValues,
    LodClamp,
    ScissorBox,
    ViewportRect,
    TileRect
);

impl Words for Box<TargetSpec> {
    fn words(&self, out: &mut Vec<u8>) {
        out.extend(TargetSpec::words(self));
    }
}

impl<T: Words, const N: usize> Words for [T; N] {
    fn words(&self, out: &mut Vec<u8>) {
        self.iter().for_each(|item| item.words(out));
    }
}

impl<A: Words, B: Words> Words for (A, B) {
    fn words(&self, out: &mut Vec<u8>) {
        self.0.words(out);
        self.1.words(out);
    }
}

impl<A: Words, B: Words, C: Words> Words for (A, B, C) {
    fn words(&self, out: &mut Vec<u8>) {
        self.0.words(out);
        self.1.words(out);
        self.2.words(out);
    }
}

/// Inline bytes are the case's own, whole and with no length before them.
impl Words for Vec<u8> {
    fn words(&self, out: &mut Vec<u8>) {
        out.extend(self);
    }
}

/// So are a list of scissor rectangles and one of viewports.
impl Words for String {
    fn words(&self, out: &mut Vec<u8>) {
        out.extend(self.as_bytes());
        out.push(0);
    }
}

impl Words for Vec<ScissorBox> {
    fn words(&self, out: &mut Vec<u8>) {
        self.iter().for_each(|item| Words::words(item, out));
    }
}

impl Words for Vec<ViewportRect> {
    fn words(&self, out: &mut Vec<u8>) {
        self.iter().for_each(|item| Words::words(item, out));
    }
}

/// An item of a range: the range writes its length before its items, since a range of two bindings
/// and one of three are two calls.
pub trait Listed: Words {}
impl Listed for Handle {}
impl Listed for StepResource {}
impl Listed for PassResource {}
impl Listed for String {}
impl<T: Words, const N: usize> Listed for [T; N] {}
impl<A: Words, B: Words> Listed for (A, B) {}
impl<A: Words, B: Words, C: Words> Listed for (A, B, C) {}

impl<T: Listed> Words for Vec<T> {
    fn words(&self, out: &mut Vec<u8>) {
        (self.len() as u32).words(out);
        self.iter().for_each(|item| item.words(out));
    }
}

/// An enum whose every kind makes one Metal call: each states its fields and the selector, which is
/// the site its answer is emitted at, so a refusal reads as the call we refused.
macro_rules! calls {
    (
        $(#[$meta:meta])*
        pub enum $Name:ident {$(
            $(#[$doc:meta])*
            $Kind:ident
                $(($value:ident: $Value:ty))?
                $({$($(#[$field_doc:meta])* $field:ident: $Field:ty),* $(,)?})?
                => $call:literal
        ),* $(,)?}
    ) => {
        $(#[$meta])*
        pub enum $Name {$(
            $(#[$doc])*
            $Kind $(($Value))? $({$($(#[$field_doc])* $field: $Field),*})?
        ),*}

        impl $Name {
            /// The selector of every kind, in declaration order.
            pub const CALLS: &'static [&'static str] = &[$($call),*];

            /// The Metal selector the kind makes.
            pub fn call(&self) -> &'static str {
                match self {
                    $(Self::$Kind { .. } => $call,)*
                }
            }
        }
    };
}
pub(crate) use calls;

/// An enum of steps: [`calls`], and each kind's parameters. They are its fields' words, in their
/// order; a kind whose recordings are keyed otherwise says so after `by`, its fields in scope.
macro_rules! steps {
    (
        $(#[$meta:meta])*
        pub enum $Name:ident {$(
            $(#[$doc:meta])*
            $Kind:ident
                $(($value:ident: $Value:ty))?
                $({$($(#[$field_doc:meta])* $field:ident: $Field:ty),* $(,)?})?
                => $call:literal $(by |$out:ident| $by:block)?
        ),* $(,)?}
    ) => {
        $crate::steps::calls! {
            $(#[$meta])*
            pub enum $Name {$(
                $(#[$doc])*
                $Kind $(($value: $Value))? $({$($(#[$field_doc])* $field: $Field),*})? => $call
            ),*}
        }

        impl $Name {
            /// The parameters the step's own call carries, for a case's input fingerprint:
            /// everything but the handles, whose numbers are a side's own.
            pub fn parameters(&self) -> Vec<u8> {
                let mut out = Vec::new();
                match self {$(
                    Self::$Kind $(($value))? $({$($field),*})? => {
                        $crate::steps::steps!(@words out [$($out $by)?] {
                            $($crate::steps::Words::words($value, &mut out);)?
                            $($($crate::steps::Words::words($field, &mut out);)*)?
                        });
                    }
                )*}
                out
            }
        }
    };
    (@words $written:ident [] $fields:block) => {
        $fields
    };
    (@words $written:ident [$out:ident $by:block] $fields:block) => {{
        let $out = &mut $written;
        $by
    }};
}
pub(crate) use steps;

#[cfg(test)]
mod tests {
    use crate::compute_pass::ComputeStep;
    use crate::indirect_commands::{ComputeCommandStep, RenderCommandStep};
    use crate::render::{RenderStep, RenderWork};
    use crate::sparse_mapping::MappingStep;

    /// Every kind of one vocabulary names a Metal call no other kind of it names. The call is the
    /// site a kind's answer is emitted at and a word of the case's fingerprint, so two kinds of one
    /// name make a comparison report cases as differing while it compares no bytes of either side.
    ///
    /// One pair shares a name: `RenderStep::UseBuffer`, an indirect command's own residency call,
    /// and `RenderStep::UseResource`. The vocabulary holds two kinds for one selector there
    /// (`useResource:usage:stages:` is `UseResourceInStages`'s too), so a rename moves which pair
    /// shares a site and leaves none unshared. It is sound only while no case holds both. So it is
    /// with a wait for one of several shared events and a signal of it, `RenderWork::WaitForEventAt`
    /// and `RenderWork::SignalEventAt`, and those of a call's one event.
    #[test]
    fn every_kind_names_a_call_of_its_own() {
        let events = ["encodeSignalEvent", "encodeWaitForEvent"];
        for (vocabulary, calls, shared) in [
            ("RenderStep", RenderStep::CALLS, &["useResource"][..]),
            ("RenderWork", RenderWork::CALLS, &events),
            ("ComputeStep", ComputeStep::CALLS, &[]),
            ("ComputeCommandStep", ComputeCommandStep::CALLS, &[]),
            ("RenderCommandStep", RenderCommandStep::CALLS, &[]),
            ("MappingStep", MappingStep::CALLS, &[]),
        ] {
            let mut sorted = calls.to_vec();
            sorted.sort_unstable();
            let twice: Vec<&str> = (sorted.windows(2))
                .filter(|pair| pair[0] == pair[1])
                .map(|pair| pair[0])
                .collect();
            assert_eq!(twice, shared, "{vocabulary}");
        }
    }
}
