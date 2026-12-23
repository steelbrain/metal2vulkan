//! The formats of a render pipeline's private logic operation (`pipeline::private_state`) into which
//! Vulkan's `logicOp` may store another code than Metal's ([`vulkan_differs`]).
//!
//! Metal applies the operation to the code of each channel of a normalized or integer attachment
//! the function writes, the fragment's code against the stored one, blending ignored and the write
//! mask kept after it (`pipeline::private_state`'s module docs). A signed normalized channel reads
//! its lowest code, `-2^(n-1)`, as -1, as it reads the code above it, and stores a result of the
//! lowest code as -1, the code above (probe `logic_operation`, an Apple M3 Max under macOS
//! 27.0.1); Vulkan's `logicOp` takes and stores the lowest code itself. A 10-bit unorm format
//! (`RGB10A2Unorm`, `BGR10A2Unorm`) operates on 16-bit codes: Metal widens each stored code to 16
//! bits (`round(d * 65535 / max)`), operates on it and the output's 16-bit code, and stores the
//! result narrowed back to the channel's code, rounded to nearest (the same probe), where Vulkan's
//! operation takes the channel's own code.
//!
//! A device without `logicOp` is refused a pipeline with an operation, naming `logicOp`
//! (`pipeline::private_state`).

use crate::metal::format::{write_conversion, WriteConversion};
use crate::metal::PixelFormat;
use crate::pipeline::lower_inputs::ChannelWrite;

/// Whether Vulkan's `logicOp` into an attachment of `pf` may store another code than Metal's
/// operation (see the module docs), as it operates on the channels' stored codes themselves: a
/// 10-bit format's, whose codes Metal widens to 16 bits, and a signed normalized one's, whose
/// lowest code Metal reads as the code above it and whose result of the lowest code it stores as
/// the code above, where Vulkan's operation takes and stores the lowest code itself (the Vulkan
/// specification's logical operations take the attachment's component value).
pub(crate) fn vulkan_differs(pf: PixelFormat) -> bool {
    let Some(WriteConversion::Rules(rules)) = write_conversion(pf) else {
        return false;
    };
    rules.iter().flatten().any(|rule| {
        matches!(
            rule,
            ChannelWrite::Snorm { .. } | ChannelWrite::Unorm { bits: 10 }
        )
    })
}

#[cfg(test)]
mod tests;
