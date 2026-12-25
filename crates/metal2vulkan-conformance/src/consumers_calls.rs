//! Programs over calls the runtime does not have, which are left to the program that uses it: what a device answers of its families
//! and limits, a residency set's bookkeeping, the errors of refused creations, a queue's priority
//! and a depth-stencil state as an argument buffer's member.
//!
//! The runtime has none of these calls, so its side answers each program with the call's refusal
//! ([`ConsumersCall::refusal`]), which the ledger holds, and Metal's answer stands for whoever
//! implements it. Each program states what holds of every Metal device: a number that is a
//! GPU's own is told as a relation.

use crate::case::Failure;

/// The programs, one a case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConsumersCall {
    /// The device's families, its feature queries and its limits, held against each other.
    FamiliesAndLimits,
    /// A residency set's adds, removes and commits, and the reads it makes resident.
    ResidencySet,
    /// The errors of creations Metal refuses.
    Errors,
    /// A library compiled from source under each option it takes.
    SourceOptions,
    /// A library's file named by URLs of several forms.
    LibraryUrls,
    /// A buffer and a texture whose contents were given up, taken back and written again.
    PurgeableContents,
    /// A library stitched of functions by a graph.
    StitchedFunction,
    /// The timestamps two passes sample.
    CounterSamples,
    /// How a queue submits, finishes and hands over its command buffers. Private.
    Submission,
    /// The priorities a command queue answers. Private.
    QueuePriorities,
    /// What a fragment function's colour and texel are stored as under each
    /// `textureWriteRoundingMode`. Private.
    WriteRounding,
    /// A depth-stencil state beside a buffer in a kernel's argument buffer.
    DepthStencilMember,
    /// The purgeable state of resources that share another's memory, or the program's.
    PurgeableKinds,
    /// A stitched library found in a binary archive.
    StitchedInArchive,
    /// A compute pipeline's `forwardProgressUsage`, `contentionRelief` and
    /// `optimizeForPersistentKernel`.
    ProgressAndRelief,
    /// What textures of a layer's kind, and their views, answer of it. Private.
    DrawableTextures,
    /// A 2D array over a buffer's bytes. Private.
    LinearArray,
    /// A library of functions the program already holds. Private.
    FunctionArray,
    /// The architecture a device's binaries are of. Private.
    TargetArchitecture,
    /// A surface one queue writes and another reads, behind the first one's submission. Private.
    SurfaceOfTwoQueues,
    /// Function constants and a stage-in descriptor reset, descriptor arrays set by whole objects,
    /// and what each type of a reflection says it is.
    DescriptorObjects,
    /// The device and the label of a fence and of a depth-stencil state.
    ObjectNames,
    /// Which textures an Apple GPU makes over a surface, by format, plane, extent and usage.
    SurfaceCells,
    /// What a texture answers of the memory it lies in: a buffer's, a surface's, another's.
    TexturePlaces,
    /// Command buffers and blit passes made of a descriptor.
    DescribedCommandBuffers,
    /// Libraries a handler is given.
    LibrariesByHandler,
    /// Libraries of a file and of a bundle, and an argument encoder of a reflected binding.
    LibraryPlaces,
    /// The drawables of a layer that lies in no window.
    LayerDrawables,
    /// Which of a heap's resources say they share bytes. Private.
    AliasedResources,
    /// A queue told to run nothing, and one told to skip its passes. Private.
    QueueSwitches,
    /// A command buffer committed and held, a wait with a time limit, an event's barrier, and an
    /// event reached by its port. Private.
    HeldAndTimed,
    /// A texture's view made at a resource index. Private.
    ViewAtAnIndex,
    /// A rate map's least factor, and a map set again by another descriptor. Private.
    RateMapReset,
    /// What a function says of itself. Private.
    FunctionAnswers,
    /// Samples stored with their positions, and resolved by a later pass.
    StoredPositions,
    /// Which textures of a two-plane format an Apple GPU makes in memory of its own.
    TwoPlaneTextures,
}

impl ConsumersCall {
    /// The runtime's answer: the call is left to the program that uses it.
    pub fn refusal(self) -> Failure {
        Failure::named(
            "TheConsumers",
            match self {
                Self::FamiliesAndLimits => {
                    "metal2vulkan-runtime answers no family, feature query of a family or device \
                     list: the program that uses metal2vulkan-runtime says which GPU it stands for"
                }
                Self::ResidencySet => {
                    "metal2vulkan-runtime makes no residency set: the program that uses \
                     metal2vulkan-runtime keeps the set and names its allocations"
                }
                Self::Errors => {
                    "metal2vulkan-runtime makes no NSError: the program that uses \
                     metal2vulkan-runtime gives each refusal Metal's domain and code"
                }
                Self::SourceOptions => {
                    "metal2vulkan-runtime compiles no Metal source: the program that uses \
                     metal2vulkan-runtime hands it a library's bytes"
                }
                Self::LibraryUrls => {
                    "metal2vulkan-runtime makes a library of its bytes and opens no file: the \
                     program that uses metal2vulkan-runtime reads the URL"
                }
                Self::PurgeableContents | Self::PurgeableKinds => {
                    "metal2vulkan-runtime keeps no purgeable state: the program that uses \
                     metal2vulkan-runtime answers it"
                }
                Self::StitchedFunction => {
                    "metal2vulkan-runtime stitches no functions: the program that uses \
                     metal2vulkan-runtime makes the graph a function"
                }
                Self::CounterSamples => "metal2vulkan-runtime makes no counter sample buffer",
                Self::Submission => {
                    "metal2vulkan-runtime's queue has no completion queue, no finish and no wait \
                     for a submission"
                }
                Self::QueuePriorities => {
                    "metal2vulkan-runtime's queue takes no priority from the program that uses \
                     metal2vulkan-runtime"
                }
                Self::WriteRounding => {
                    "metal2vulkan-runtime's render pipeline takes no textureWriteRoundingMode"
                }
                Self::DepthStencilMember => {
                    "metal2vulkan-runtime takes no depth-stencil state in an argument buffer"
                }
                Self::StitchedInArchive => {
                    "metal2vulkan-runtime stitches no functions and archives no library: the \
                     program that uses metal2vulkan-runtime keeps the graph it stitched"
                }
                Self::ProgressAndRelief => {
                    "metal2vulkan-runtime's compute pipeline takes no forwardProgressUsage, \
                     contentionRelief or optimizeForPersistentKernel"
                }
                Self::DrawableTextures => {
                    "metal2vulkan-runtime's texture answers neither isFramebufferOnly nor \
                     isDrawable: the program that uses metal2vulkan-runtime keeps them"
                }
                Self::LinearArray => "metal2vulkan-runtime makes no 2D array over a buffer",
                Self::FunctionArray => {
                    "metal2vulkan-runtime makes no library of functions: the program that uses \
                     metal2vulkan-runtime holds them"
                }
                Self::TargetArchitecture => {
                    "metal2vulkan-runtime answers no architecture: the program that uses \
                     metal2vulkan-runtime says which GPU it stands for"
                }
                Self::SurfaceOfTwoQueues => {
                    "metal2vulkan-runtime's command buffer has no wait for its submission"
                }
                Self::DescriptorObjects => {
                    "metal2vulkan-runtime's descriptors and types are values: the program that uses \
                     metal2vulkan-runtime keeps the objects they stand for"
                }
                Self::ObjectNames => {
                    "metal2vulkan-runtime labels no fence and no depth-stencil state: the program \
                     that uses metal2vulkan-runtime keeps their names"
                }
                Self::SurfaceCells => {
                    "metal2vulkan-runtime makes no texture of an IOSurface by its planes' numbers: \
                     the program that uses metal2vulkan-runtime decides which it makes"
                }
                Self::TexturePlaces => {
                    "metal2vulkan-runtime's texture answers no bufferOffset, bufferBytesPerRow, \
                     iosurfacePlane or rootResource"
                }
                Self::DescribedCommandBuffers => {
                    "metal2vulkan-runtime makes no command buffer or blit encoder of a descriptor"
                }
                Self::LibrariesByHandler => {
                    "metal2vulkan-runtime compiles no Metal source and stitches no functions, with \
                     a handler or without"
                }
                Self::LibraryPlaces => {
                    "metal2vulkan-runtime opens no file or bundle, and makes no argument encoder \
                     of a binding"
                }
                Self::LayerDrawables => {
                    "metal2vulkan-runtime makes no layer and no drawable: the program that uses \
                     metal2vulkan-runtime presents"
                }
                Self::AliasedResources => {
                    "metal2vulkan-runtime's resources answer neither doesAliasResource: nor \
                     isPurgeable"
                }
                Self::QueueSwitches => {
                    "metal2vulkan-runtime's queue has no executionEnabled and no skipRender"
                }
                Self::HeldAndTimed => {
                    "metal2vulkan-runtime holds no committed command buffer, gives a wait no time \
                     limit, and makes no event of a port"
                }
                Self::ViewAtAnIndex => {
                    "metal2vulkan-runtime makes no view at a resource index of the program's"
                }
                Self::RateMapReset => {
                    "metal2vulkan-runtime's rate map has no least factor and is not set again"
                }
                Self::FunctionAnswers => {
                    "metal2vulkan-runtime's function answers no renderTargetArrayIndexType, \
                     returnType or bitCodeHash"
                }
                Self::StoredPositions => "metal2vulkan-runtime's store action takes no options",
                Self::TwoPlaneTextures => {
                    "metal2vulkan-runtime answers no texture of a format with nil: the program that \
                     uses metal2vulkan-runtime decides which it makes"
                }
            },
        )
    }

    /// The Metal source of the program's functions, which its Metal side compiles.
    pub fn sources(self) -> &'static [&'static str] {
        match self {
            Self::FamiliesAndLimits
            | Self::PurgeableContents
            | Self::PurgeableKinds
            | Self::Submission
            | Self::QueuePriorities
            | Self::DrawableTextures
            | Self::LinearArray
            | Self::TargetArchitecture
            | Self::SurfaceOfTwoQueues
            | Self::ObjectNames
            | Self::SurfaceCells
            | Self::TexturePlaces
            | Self::DescribedCommandBuffers
            | Self::LayerDrawables
            | Self::AliasedResources
            | Self::HeldAndTimed
            | Self::ViewAtAnIndex
            | Self::RateMapReset
            | Self::TwoPlaneTextures => &[],
            Self::WriteRounding => &[STORES_ITS_TEXEL],
            Self::ResidencySet | Self::LibraryUrls | Self::LibraryPlaces => &[READS_BY_ADDRESS],
            Self::Errors => &[REFUSED, REFUSABLE],
            Self::SourceOptions => &[TELLS_ITS_OPTIONS, DOUBLES, CALLS_THE_DOUBLER],
            Self::StitchedFunction | Self::StitchedInArchive | Self::FunctionArray => &[STITCHABLE],
            Self::LibrariesByHandler => &[STITCHABLE, WARNED, REFUSED],
            Self::CounterSamples | Self::QueueSwitches => &[REFUSABLE],
            Self::FunctionAnswers => &[FUNCTION_KINDS],
            Self::StoredPositions => &[PLACED],
            Self::ProgressAndRelief => &[REFUSABLE],
            Self::DepthStencilMember => &[STATE_AND_WORDS],
            Self::DescriptorObjects => &[TELLS_ITS_CONSTANT, KINDS],
        }
    }
}

/// The words each kernel here reads and writes.
pub const WORDS: usize = 64;

/// The factor and the addend [`READS_BY_ADDRESS`] and [`STATE_AND_WORDS`] put on each word.
pub const STEP: [u32; 2] = [3, 1];

/// A kernel that reads a buffer no encoder is told of, through its address.
pub const READS_BY_ADDRESS: &str = "\
#include <metal_stdlib>
using namespace metal;

struct Held { device const uint *words; };

kernel void cc_read(constant Held &held [[buffer(0)]], device uint *out [[buffer(1)]],
                    uint at [[thread_position_in_grid]])
{
    out[at] = held.words[at] * 3 + 1;
}
";

/// A kernel no Metal compiler takes: it names what nothing declares.
pub const REFUSED: &str = "\
#include <metal_stdlib>
using namespace metal;

kernel void cc_refused(device uint *out [[buffer(0)]])
{
    out[0] = cc_declared_nowhere;
}
";

/// A kernel Metal's compiler takes with a warning: it keeps a value nothing reads.
pub const WARNED: &str = "\
#include <metal_stdlib>
using namespace metal;

kernel void cc_warned(device uint *out [[buffer(0)]])
{
    uint cc_kept_for_nothing = 3;
    out[0] = 1;
}
";

/// Functions that compile, and that a creation refuses for what it is given with them: a kernel
/// of a `uint` function constant, one whose second buffer lies where a constant says, and a fragment function that reads what the vertex function does
/// not write.
pub const REFUSABLE: &str = "\
#include <metal_stdlib>
using namespace metal;

constant uint cc_count [[function_constant(0)]];

kernel void cc_counted(device uint *out [[buffer(0)]], uint at [[thread_position_in_grid]])
{
    out[at] = cc_count + at;
}

constant int cc_place [[function_constant(1)]];

kernel void cc_undecided(device uint *out [[buffer(0)]],
                         device const uint *from [[buffer(cc_place)]],
                         uint at [[thread_position_in_grid]])
{
    out[at] = from[at];
}

kernel void cc_plain(device uint *out [[buffer(0)]], uint at [[thread_position_in_grid]])
{
    out[at] = at;
}

struct Written { float4 at [[position]]; };
struct Read { float4 at [[position]]; float4 tint [[user(cc_tint)]]; };

vertex Written cc_corner(uint id [[vertex_id]])
{
    return { float4(id == 1 ? 3 : -1, id == 2 ? 3 : -1, 0, 1) };
}

fragment float4 cc_tinted(Read in [[stage_in]])
{
    return in.tint;
}
";

/// A kernel that writes a macro's value, whether another macro is there, and the language version
/// it was compiled for.
pub const TELLS_ITS_OPTIONS: &str = "\
#include <metal_stdlib>
using namespace metal;

kernel void cc_told(device uint *out [[buffer(0)]])
{
    out[0] = CC_COUNT;
#ifdef CC_ABSENT
    out[1] = 1;
#else
    out[1] = 2;
#endif
    out[2] = __METAL_VERSION__;
}
";

/// A dynamic library's function, and a kernel that calls it.
pub const DOUBLES: &str = "\
#include <metal_stdlib>
using namespace metal;

__attribute__((visibility(\"default\"))) uint cc_doubled(uint word) { return word * 2; }
";
pub const CALLS_THE_DOUBLER: &str = "\
#include <metal_stdlib>
using namespace metal;

extern uint cc_doubled(uint word);

kernel void cc_calls(device uint *out [[buffer(0)]], uint at [[thread_position_in_grid]])
{
    out[at] = cc_doubled(at + 7);
}
";

/// A kernel that writes from its function constant, or from 77 where the constant has no value.
pub const TELLS_ITS_CONSTANT: &str = "\
#include <metal_stdlib>
using namespace metal;

constant uint cc_held [[function_constant(0)]];
constant uint cc_from = is_function_constant_defined(cc_held) ? cc_held : 77;

kernel void cc_tells(device uint *out [[buffer(0)]], uint at [[thread_position_in_grid]])
{
    out[at] = cc_from + at;
}
";

/// A kernel whose argument holds a member of each kind a reflection has a type for.
pub const KINDS: &str = "\
#include <metal_stdlib>
using namespace metal;

struct Inner { float2 lanes; ushort words[4]; };

struct Held {
    uint word;
    float4 rows[3];
    Inner inner;
    Inner many[2];
    device float *at;
    texture2d<float> seen;
};

kernel void cc_kinds(device uint *out [[buffer(0)]], constant Held &held [[buffer(1)]])
{
    out[0] = held.word + held.many[1].words[3];
}
";

/// The language versions [`TELLS_ITS_OPTIONS`] is compiled for, as `MTLLanguageVersion`'s raw
/// values: 2.4, 3.0 and 3.2.
pub const VERSIONS: [u32; 3] = [0x2_0004, 0x3_0000, 0x3_0002];

/// The value `CC_COUNT` is defined as.
pub const COUNT: u32 = 41;

/// A kernel whose argument buffer holds a depth-stencil state before the buffer it reads.
pub const STATE_AND_WORDS: &str = "\
#include <metal_stdlib>
using namespace metal;

struct Held {
    depth_stencil_state state [[id(0)]];
    device const uint *words [[id(1)]];
};

kernel void cc_beside(constant Held &held [[buffer(0)]], device uint *out [[buffer(1)]],
                      uint at [[thread_position_in_grid]])
{
    out[at] = held.words[at] * 3 + 1;
}
";

/// A rectangle over the whole target, and a fragment function that stores a buffer's texel for its
/// pixel as its colour and by a texture write.
pub const STORES_ITS_TEXEL: &str = "\
#include <metal_stdlib>
using namespace metal;

vertex float4 cc_whole(uint id [[vertex_id]])
{
    return float4(id == 1 ? 3 : -1, id == 2 ? 3 : -1, 0, 1);
}

fragment float4 cc_stores(float4 at [[position]], device const float4 *texels [[buffer(0)]],
                          texture2d<float, access::write> written [[texture(0)]])
{
    uint2 pixel = uint2(at.xy);
    float4 texel = texels[pixel.y * 8 + pixel.x];
    written.write(texel, pixel);
    return texel;
}
";

/// The side of [`STORES_ITS_TEXEL`]'s targets.
pub const ROUNDED_SIDE: u32 = 8;

/// The texels [`STORES_ITS_TEXEL`] stores, as `f32` bits: around 1 and around 1/3's place in a half
/// float, the texel a quarter, a half and three quarters of the way from one half to the next, of
/// both signs, and the values about the largest half.
pub fn rounded_texels() -> Vec<u32> {
    let step = 1.0f32 / 1024.0;
    let ways = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75];
    let bases = [1.0f32, 1.0 + step, 0.25, 512.0];
    let mut texels: Vec<f32> = Vec::new();
    for base in bases {
        let step = base.log2().floor().exp2() * step;
        for way in ways {
            texels.push(base + way * step);
            texels.push(-(base + way * step));
        }
    }
    texels.extend([
        65504.0, 65519.0, 65520.0, 65535.0, -65504.0, -65519.0, -65520.0, 0.0,
    ]);
    let all = (ROUNDED_SIDE * ROUNDED_SIDE * 4) as usize;
    (texels.iter().cycle().take(all))
        .map(|texel| texel.to_bits())
        .collect()
}

/// Two functions a graph is made of, and a kernel that calls the graph's.
pub const STITCHABLE: &str = "\
#include <metal_stdlib>
using namespace metal;

[[stitchable]] uint cc_added(uint a, uint b) { return a + b; }
[[stitchable]] uint cc_scaled(uint a) { return a * 3; }

[[visible]] uint cc_graph(uint a, uint b);

kernel void cc_through(device uint *out [[buffer(0)]], uint at [[thread_position_in_grid]])
{
    out[at] = cc_graph(at, 7);
}
";

/// Functions of each kind, two of them with a layer in what they return.
pub const FUNCTION_KINDS: &str = "\
#include <metal_stdlib>
using namespace metal;

struct Word { float4 at [[position]]; uint layer [[render_target_array_index]]; };
struct HalfWord { float4 at [[position]]; ushort layer [[render_target_array_index]]; };

vertex Word ck_layer_word(uint id [[vertex_id]]) { return { float4(id), id }; }
vertex HalfWord ck_layer_half_word(uint id [[vertex_id]]) { return { float4(id), ushort(id) }; }
vertex float4 ck_no_layer(uint id [[vertex_id]]) { return float4(id); }

fragment half4 ck_color() { return 1; }

kernel void ck_kernel(device float4 *out [[buffer(3)]], texture2d<half> from [[texture(1)]],
                      sampler by [[sampler(2)]], uint at [[thread_position_in_grid]])
{
    out[at] = float4(from.sample(by, float2(at), level(0)));
}

[[visible]] float ck_visible(float a) { return a; }
[[stitchable]] uint3 ck_stitchable(uint a) { return a; }
";

/// A triangle of corners a buffer holds, and white.
pub const PLACED: &str = "\
#include <metal_stdlib>
using namespace metal;

vertex float4 ck_placed(uint id [[vertex_id]], constant float4 *corners [[buffer(0)]])
{
    return corners[id];
}

fragment float4 ck_white() { return 1; }
";

/// The command buffers [`ConsumersCall::Submission`] commits before it asks its queue to finish.
pub const FINISHED: usize = 3;
/// The value [`ConsumersCall::Submission`]'s scheduled signal gives its event.
pub const SIGNALLED: u64 = 5;
/// The label of the dispatch queue [`ConsumersCall::Submission`] has its handlers run on.
pub const HANDLERS: &str = "cc.handlers";
