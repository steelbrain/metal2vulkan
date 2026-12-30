//! The data and texture types of AIR's `air.arg_type_name`: the MSL spelling of an argument's or a
//! member's type, which is the only place AIR states a texture's type, a texture's component type,
//! or a buffer's vector and matrix shape (an opaque-pointer module erases them). The grammar is
//! the MSL type grammar, not a list of names: a scalar, an optional vector width or `CxR` matrix
//! shape, an optional `packed_` prefix; a texture template with its component type.

use crate::metal::{DataType, TextureType};

/// The MSL and OpenCL C scalar types and the `MTLDataType` name each one's family has.
const SCALARS: [(&str, &str); 13] = [
    ("float", "Float"),
    ("half", "Half"),
    ("double", "Double"),
    ("bfloat", "BFloat"),
    ("int", "Int"),
    ("uint", "UInt"),
    ("short", "Short"),
    ("ushort", "UShort"),
    ("char", "Char"),
    ("uchar", "UChar"),
    ("long", "Long"),
    ("ulong", "ULong"),
    ("bool", "Bool"),
];

/// The MSL packed pixel types (`rgba8unorm<half4>`) and the rest of each one's `MTLDataType` name.
const PIXELS: [(&str, &str); 16] = [
    ("r8unorm", "R8Unorm"),
    ("r8snorm", "R8Snorm"),
    ("r16unorm", "R16Unorm"),
    ("r16snorm", "R16Snorm"),
    ("rg8unorm", "RG8Unorm"),
    ("rg8snorm", "RG8Snorm"),
    ("rg16unorm", "RG16Unorm"),
    ("rg16snorm", "RG16Snorm"),
    ("rgba8unorm", "RGBA8Unorm"),
    ("srgba8unorm", "RGBA8Unorm_sRGB"),
    ("rgba8snorm", "RGBA8Snorm"),
    ("rgba16unorm", "RGBA16Unorm"),
    ("rgba16snorm", "RGBA16Snorm"),
    ("rgb10a2", "RGB10A2Unorm"),
    ("rg11b10f", "RG11B10Float"),
    ("rgb9e5", "RGB9E5Float"),
];

/// The `MTLDataType` of an MSL scalar, vector or matrix type (`float`, `uint4`, `half3x3`,
/// `packed_float3`), of a packed pixel type whatever type it is read as (`rg11b10f<float3>`), or of
/// an OpenCL C `double` or vector of 8 or 16, or `None` for any other spelling.
pub(crate) fn data_type(name: &str) -> Option<DataType> {
    if let Some((pixel, _)) = name.split_once('<') {
        let (_, stated) = PIXELS.iter().find(|(msl, _)| *msl == pixel)?;
        return DataType::from_name(&format!("MTLDataType{stated}"));
    }
    let name = name.strip_prefix("packed_").unwrap_or(name);
    let (base, family) = SCALARS
        .iter()
        .find(|(msl, _)| name.starts_with(msl))
        .copied()?;
    let shape = &name[base.len()..];
    let valid = match shape.as_bytes() {
        [] => true,
        [n] if (b'2'..=b'4').contains(n) => true,
        // OpenCL C's wider vectors, which it has of every scalar but `bool`.
        b"8" | b"16" => !matches!(family, "Bool" | "BFloat"),
        // Matrices exist for float and half only.
        [c, b'x', r] => {
            matches!(family, "Float" | "Half")
                && (b'2'..=b'4').contains(c)
                && (b'2'..=b'4').contains(r)
        }
        _ => false,
    };
    if !valid {
        return None;
    }
    DataType::from_name(&format!("MTLDataType{family}{shape}"))
}

/// The pointee AIR names for a pointer to no type (`device void *`), beside which it states no size
/// and no alignment.
pub(super) const NO_POINTEE: &str = "void";

/// The `MTLDataType` of the type a pointer that is no struct's points at: `None` for `void`, as
/// Metal answers (the conformance case `function-bindings-void-buffers`), else [`data_type`]'s.
pub(super) fn pointee_type(name: &str) -> Option<DataType> {
    match name {
        NO_POINTEE => Some(DataType::None),
        name => data_type(name),
    }
}

/// The types `MTLDataType` has a value of their own for that [`plain_member_type`] refuses: what
/// Metal answers for a member of one was not recorded.
const UNRECORDED_MEMBERS: [&str; 6] = [
    "acceleration_structure",
    "intersection_function_table",
    "compute_pipeline_state",
    "render_pipeline_state",
    "depth_stencil_state",
    "tensor",
];

/// The `MTLDataType` of a member that a structure AIR describes as plain data names by its type
/// alone: no argument index, and no members of its own. Such a structure is a function's by a
/// reference to an array of no length (`constant T (&)[]`), and of a pointer or a resource in it
/// AIR states no more than its place, its eight bytes and the name of the type it leads to. Metal
/// takes the name for the member's own type: a `device ulong *` is `ULong`, as a `ulong` beside it
/// is, a `visible_function_table` its own, and `None` a pointer to a structure, to an atomic or to
/// `void`, a texture, a sampler, a command buffer, and an array of textures or of samplers (the
/// conformance case `reflection-arrays-of-holders`). Any other name is a structure's, which is the
/// program's own: [`data_type`] names every number `MTLDataType` holds, and AIR writes an
/// enumeration as the number it is made of. `None` for a type whose answer was not recorded.
pub(super) fn plain_member_type(name: &str) -> Option<DataType> {
    let element = array_element(name);
    if element != name {
        let recorded = element == "sampler" || texture(element).is_some();
        return recorded.then_some(DataType::None);
    }
    match name.split_once('<').map_or(name, |(ty, _)| ty) {
        "visible_function_table" => Some(DataType::VisibleFunctionTable),
        ty if UNRECORDED_MEMBERS.contains(&ty) => None,
        _ => Some(data_type(name).unwrap_or(DataType::None)),
    }
}

/// A texture argument's or member's type: its texture type, component type, and whether it is a
/// depth texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Texture {
    pub texture_type: TextureType,
    pub data_type: DataType,
    pub depth: bool,
}

/// The MSL texture templates: (name, texture type, depth).
const TEXTURES: [(&str, TextureType, bool); 16] = [
    ("texture1d", TextureType::Type1D, false),
    ("texture1d_array", TextureType::Type1DArray, false),
    ("texture2d", TextureType::Type2D, false),
    ("texture2d_array", TextureType::Type2DArray, false),
    ("texture2d_ms", TextureType::Type2DMultisample, false),
    (
        "texture2d_ms_array",
        TextureType::Type2DMultisampleArray,
        false,
    ),
    ("texture3d", TextureType::Type3D, false),
    ("texturecube", TextureType::Cube, false),
    ("texturecube_array", TextureType::CubeArray, false),
    ("texture_buffer", TextureType::TextureBuffer, false),
    ("depth2d", TextureType::Type2D, true),
    ("depth2d_array", TextureType::Type2DArray, true),
    ("depth2d_ms", TextureType::Type2DMultisample, true),
    (
        "depth2d_ms_array",
        TextureType::Type2DMultisampleArray,
        true,
    ),
    ("depthcube", TextureType::Cube, true),
    ("depthcube_array", TextureType::CubeArray, true),
];

/// The component AIR names for a texture whose type states none: an OpenCL C image's
/// (`texture2d<unknown, read>`), read as float, int or uint by each call. Metal reflects such a
/// texture's data type as `MTLDataTypeNone`, whatever the calls read it as (an `image1d_t`,
/// `image1d_array_t`, `image2d_t` and `image3d_t` read with `read_imagef`, `read_imagei`,
/// `read_imageui` and `read_imageh`, written, only queried or unused, in a pipeline of OpenCL mode,
/// measured on an M3 Max under macOS 27.0.1 by the conformance crate's
/// `probes/opencl_image_reflection.m`).
const NO_COMPONENT: &str = "unknown";

/// The texture an MSL texture type names (`texture2d<float, sample>`, `depth2d<float, read>`),
/// of data type `None` where AIR names its component unknown ([`NO_COMPONENT`]), or `None` for any
/// other spelling.
pub(super) fn texture(name: &str) -> Option<Texture> {
    let (template, rest) = name.split_once('<')?;
    let args = rest.strip_suffix('>')?;
    let component = args.split(',').next()?.trim();
    let (_, texture_type, depth) = TEXTURES.iter().find(|(t, _, _)| *t == template)?;
    let data_type = match component {
        NO_COMPONENT => DataType::None,
        component => data_type(component)?,
    };
    Some(Texture {
        texture_type: *texture_type,
        data_type,
        depth: *depth,
    })
}

/// The element type an MSL `array<T, N>` names, or the name itself when it is no such array.
pub(super) fn array_element(name: &str) -> &str {
    name.strip_prefix("array<")
        .and_then(|rest| rest.strip_suffix('>'))
        .and_then(|inner| inner.rsplit_once(','))
        .map_or(name, |(element, _)| element.trim())
}
