# Resource IDs

A Metal texture's or sampler's `gpuResourceID` is a 64-bit value that a shader reads from an
argument buffer or a buffer of its own and then samples, reads or writes through. Under the
translator's identity binding domains the ID is computed on the guest's side, with no round trip
to the runtime, from the index the consumer grants and the object's Metal descriptor:

```text
gpuResourceID = index | word << 32
```

The low 32 bits are the index into the pipeline's heap arrays (set 1, [API.md](API.md) section 5);
the high 32 bits are the word, which carries what a shader reads of the object beyond its
descriptor. Both are pure functions of what the guest already holds, so the same program produces
the same IDs on every run, and a replay reproduces them.

## Index classes

| Class | Index | Object | Arrays it is valid in |
|---|---|---|---|
| nil | 0 | nil (the ID 0) | none |
| texture | 1 to 65,535 | a texture of any usage a shader reaches: `MTLTextureUsageShaderRead`, `MTLTextureUsageShaderWrite`, `MTLTextureUsageUnknown`, or `MTLTextureUsageRenderTarget` of a colour pixel format, which a fragment function reads through its attachment | the sampled-image array and the storage-image array |
| sampler | 1 to 3,999 | a sampler | the sampler arrays |

A texture of any usage may be placed at any index of the texture class. A texture with a storage
element (shader-write or unknown usage, of a format the device stores through a storage image
declared without a format) writes the element of both image arrays at its index; any other
texture writes its sampled-image element and leaves its storage-image element null. A colour
render target made without shader reads writes its sampled-image element too where it has one
sample and its image holds its format as itself or as an extended-range format's codes
(`BGR10_XR`, `BGRA10_XR`, their `_sRGB` twins, `RGB10A8_2P_XR10`), as Metal reads it all the same; any
other leaves it null. A draw that reads a target as an attachment of its own pass (`[[color(n)]]`) reads the
runtime's second element at its index plus 65,536, which no resource ID reaches. A texture no shader reaches, a depth or stencil target made
for neither, has no index. A texture view takes its own index of the texture class, and so does
a texture buffer, whose elements are the texel-buffer arrays' (below).

A slot reaches its texture's elements only where the texture's usage holds what the function's
access there asks: `ShaderRead` for a `sample` or `read` slot, a size query alone included (or a
colour render target with a sampled-image element, above), `ShaderWrite` for a `write` or `read_write` slot, and both for a `read_write` slot the function
reads (Metal's unknown usage takes every access; a view's usage is its texture's). Metal's
validation asks the same, but asks both at every `read_write` slot, by the declared access, one
the function only writes included. A runtime refuses a dispatch or draw
whose function uses a slot whose texture lacks it (the runtime's
`Refusal::TextureUsageAtSlot`): such a slot would read element 0's or a null element's zeros and
drop its writes, where plain Metal reads the texture, and writes it in some cases and not in others.

An index has one owner, the object placed there last, as Metal's later texture at a resource ID
takes the ID. A texture or a sampler placed at an index another object holds, a live one or one
the program released that work in flight still holds, writes its elements and owns the index at
once; where the earlier texture had a storage element and the later has none, the later one
writes that element null, so nothing stale answers there. The earlier object's release, and its
teardown once its work retires, touch neither the index nor its elements; the owner's empties
them. Vulkan does not define that write where work in flight uses the element. Keeping it away is
the consumer's duty, not the program's: Metal hands a released ID out again at once (seen on a
Radeon Pro 5300M), so a consumer keeps a released ID back from the program until every command
buffer committed before the release has retired. The runtime does not check it, and does not refuse
the placement: between that retirement and the index's vacate the placement is defined, and the
displaced form is for that window.

## The arrays

Under the identity domains set 1 has one layout for every pipeline: binding 0 is the sampled-image
array of 65,536 elements, binding 1 the storage-image array of 65,536, bindings 2, 3, 4 and 7 the
sampler arrays of 4,000 elements each, and bindings 5 and 6 the uniform and the storage
texel-buffer arrays of 65,536 elements each, every one partially bound, updated after binding and
while unused elements are pending, and seen by every stage. Shaders declare the arrays unsized, so
a consumer's layout may hold more elements than these; the runtime's sampler arrays hold 8,000,
the last 4,000 for sampler states bound with LOD clamps of their own, which no ID a program
writes reaches, its sampled-image array 131,072, the last 65,536 the second elements (plus an
optional 4,096-element fetch tail past `2 * 65,536` for unswizzled `[[color(n)]]` fetches of
swizzled attachments, and for fetches of a level, slice or cube's face past a texture's first, when the device's update-after-bind limits hold it), and its
storage-image array 131,072, the last 65,536 the level elements: runs of
1, 2, 4, 8 or 16, each the single-level storage views of one texture's levels in order from its first,
which a slot written or read at a level other than the constant 0 indexes. The slot pushes the
run's first element (`PushField::TextureLevelBase`) beside the texture's level count
(`PushField::TextureLevels`), and an access at level `l` takes element
`first + min(l, max(count, 1) - 1)` only where `l < count`; a texture of one level pushes its own
index, and nil 0 with count 0. A function that reaches a storage texture by its ID at such a level
has nothing pushed for it: it reads entry `i`, the ID's index, of a table of 65,536 `u32`s at the
address the consumer pushes (`PushField::HandleLevels`), a `metal::resource_word::HandleLevels`: the
run's first element in bits 0-23 and the last level in bits 24-31, or 0, one level. It takes level
0 from element `i`, as its accesses at the constant level 0 and its atomics do, so that one
descriptor holds each texel, and each later level from the run. A function that updates a `ulong`
texel by a texture atomic takes every level from a run of `R64_UINT` views of the texture's levels
instead, in the same elements: at a slot from element `PushField::TextureWordBase` on, and through an
ID from the run its entry names in a second table of the same form (`PushField::HandleWords`), where
0 is a texture without such views, which its reads and writes then reach at element `i`.
No ID reaches a level element. Element `i` of each image array is the
texture whose ID holds index `i`, and element `i` of each texel-buffer array the texture buffer
whose ID holds it (a read texture buffer is a uniform texel buffer, a written one a storage texel
buffer), so the consumer writes an element once, as it makes the texture, for every pipeline; a
texture's texel-buffer elements and a texture buffer's image elements are null. Element 0 is a null
descriptor (`nullDescriptor`, which the floor requires): a nil texture sizes 0, reads and samples
zero, and drops a store, as Metal answers for a nil texture, with no code in the shader. So is every
image and texel-buffer element no texture owns: the runtime writes every element at device
creation, a null descriptor in each image and texel-buffer array and a default sampler (nearest,
clamped to the edge, every level reached: `maxLod` is `VK_LOD_CLAMP_NONE`; the comparison array's
compares with `NEVER`) in each sampler array, as Vulkan has no null sampler, and writes an element back to that once its owner goes. An index
nobody owns, nil, freed or stale, reads as nil and cannot reach a destroyed view or sampler. Each
texture class a shader declares (its shape, numeric type and depth
comparison, sampled, or storage without a format, or storage of `R32Uint` or `R32Sint` for a
texture atomic, of `R64_UINT` for one of a `ulong` texture, or of `RG32Uint` for a `ulong` texture's
reads and writes; a texture buffer's of
the same, a texel buffer) is a variable of its descriptor type's binding.

A shader takes a texture slot's ID from the slot's push field (`PushField::SlotGuestBase`), and an
argument buffer's texture's ID from the member's 8 bytes, with no table between; so also from the 8
bytes at any place the function reads as a texture, whatever its buffer is declared. It indexes the
arrays with the low word, answers `is_null_texture` by whether the index is 0, and,
where it checks a `read` itself (a device without `robustImageAccess2`), takes an out-of-bounds
alpha of 1 from bit 12 of the word. A texture buffer whose word names a format the device holds
as words takes its format, its texels per word, whether a texel is two words and its padding from
bits 0-10 of its word, and the shader learns that the device holds it as words from its code and,
where the device's answer for its format differs with the usage, bit 11. A slot's `read` through a sampler (MSL 4.1), and an argument
buffer's texture's, takes the border texel an index outside the level reads on a border axis from
bits 0-11 of the word, for the sampler's border color; a texture buffer's whose word has bit 13
set, from the border texels of the format its code names, as an argument buffer's texture buffer
held as words does from the code its handle carries. A `float` or `half` sample, gather or read of a
sampled colour image tests the word's format for `BGR10_XR` (554), `BGRA10_XR` (552) and
`RGB10A8_2P_XR10` (550), whose
images hold their codes as UNORM, and maps each lane that bits 0-11 mark as a channel's ([The forms](FORMS.md#the-forms)); at a slot `LoweringInputs::xr_srgb_slots` names the test also takes
`BGR10_XR_sRGB` (555) and `BGRA10_XR_sRGB` (553), whose colours the site then decodes; a function that makes such a read of an
argument buffer's texture carries the
test in bit 30 of the texture's handle, beside the word's bits 0-13. The runtime writes a slot's ID, so its index is an element;
the program writes an argument buffer's, so the shader masks its index to its low 16 bits: a bad
ID reads the element at `index & 0xFFFF`, never one outside the arrays.

Element `i` of each sampler array is a device sampler made of the sampler whose ID holds index `i`,
one per use, which the shader picks by the instruction and the texture's numeric type: binding 2 for
a plain sample, 3 for a depth comparison, 4 for a texture of an integer format, every filter
nearest, and 7 beside 2 for a sample of an extended-range texture that reads a border, the plain
one's sampler with another border color. The consumer makes each from the descriptor (its reduction
mode and anisotropy included); a min or mag filter of `Cubic`, Metal's undeclared raw value 2, is
made as nearest ([Accepted differences](ACCEPTED-DIFFERENCES.md)). A shader takes a runtime sampler slot's ID
from the slot's push field, samples through the element its low word indexes, and reads the word's
fields where a sample depends on them (pixel coordinates, a nearest pixel sampler).

A sampled cube's or cube array's element, a depth cube's or depth cube array's included, is its cube
view, whose texels no fetch addresses, so a `read` of it by face (`read(coord, face, lod)`, and with
the cube index for a cube array; a depth read answers the sample's first component) samples that
view through element 0 of binding 2, or of binding 4 for an integer texture, which no ID reaches:
the default sampler, nearest with every level reached. It samples at the direction of the texel's
centre on the face and at the read's level as an explicit level, which reads exactly that texel; the
shader tests the coordinate against the level's extent, the face against 6, the cube index against
the cube count and the level against the level count itself, and reads Metal's out-of-bounds texel
(its alpha from the word) outside them. A consumer that lays the arrays out itself places that
default sampler at element 0 of both.

A constexpr sampler has no ID: the consumer places a device sampler of it (the function's
`PushField::ConstexprSampler` names it and its use, and `CombinedSampler::constexpr_sampler`
describes it) at an index of the use's array and pushes that index as a `u32`. Its coordinates
are normalized; the shader scales a pixel sampler's coordinate itself. It samples with its own
address modes. A shader takes an argument buffer's sampler's ID from the member's 8 bytes,
samples through the element of its use's array that its low word indexes, and reads the word's
fields as a runtime sampler slot's. The program writes the ID, so the shader compares its index
with the arrays' length: an index of 4,000 or more reads element 0, the default sampler, never one
outside the arrays.

## The texture word

`metal2vulkan::metal::resource_word::TextureWord::of(pixelFormat, swizzle)`:

| Bits | Field |
|---|---|
| 0-11 | the border texels: bit `3c + b` is set where channel `c` (0 red, 1 green, 2 blue, 3 alpha) reads 1 rather than 0 outside the level for border color `b` (`MTLSamplerBorderColor`'s raw value) |
| 12 | the format has no alpha, so an out-of-bounds `read` reads alpha 1 |
| 13 | a two-plane YCbCr texture held as its planes: its surface's codes are full range (`420f`, `xf20`); 0 for video range (`420v`, `x420`) |
| 14-15 | a two-plane YCbCr texture held as its planes: its surface's matrix, 0 BT.601 (or none), 1 BT.709, 2 BT.2020; 3 is reserved |
| 16-31 | the `MTLPixelFormat` raw value |

The border texels are taken after the swizzle. A color format's channels are its own, a missing
red, green or blue reads 0 and a missing alpha reads 1; `A8Unorm`'s alpha is the color's red; a
format held rotated (`ARGB8Unorm`) reads red from the color's green, green from its blue, blue from
its alpha and alpha from its red; a depth or stencil format reads as red, green and blue, alpha 1.
Bits 13-15 are 0 for every format but a two-plane YCbCr one held as its planes
(`metal::format::plane_formats`: `YCBCR8_420_2P`, `YCBCR8_422_2P`, `YCBCR8_444_2P`,
`YCBCR10_420_2P`, `YCBCR10_422_2P`, `YCBCR10_444_2P`, the `_sRGB` twins of these, `RGB8_420_2P`,
`RGB8_444_2P` and `RGB10_420_2P`), whose format code scopes them:
`TextureWord::of_ycbcr(pixelFormat, swizzle, range, matrix)` takes the surface's range and matrix
beside the descriptor, as Metal makes such a texture only over a surface, and
`TextureWord::ycbcr_conversion` reads them back, refusing the reserved matrix value 3
(`ReservedYCbCrMatrix`). An `RGB*_2P` texture's word carries them too, though its texels, the
codes themselves, do not read them. Every pixel format's raw value is above 0, so a texture's word
is never 0. The placeholders (`Invalid`, `Unspecialized`) and the formats the translator holds no
texture of or only copies have no word.

## A heap handle's marks

A function that reads an argument buffer's texture holds, from the load of its ID, a 32-bit
handle: the element index in bits 0-15 and, in bits 16-29, the word's bits 0-13, and, where the
function's lookup is flagged, the word's out-of-bounds alpha in bit 31. Where the function is
lowered for the textures that need it, the load replaces the word's bits with marks its readers
test. The marks are the translator's own, formed in the shader from the word; no ID carries them.

| Texture | Bits 28-30 | Bits 16-23 |
|---|---|---|
| 4:2:2 (`LoweringInputs::chroma_handles`) | 29 | 16: `BGRG422`; the rest 0 |
| `BGR10_XR`, `BGRA10_XR` | 30; 28 is the word's bit 12 | the word's bits 0-13 in bits 16-29 |
| `RGB10A8_2P_XR10` | 29 and 30 | the word's bits 0-12 in bits 16-28 |
| `R10UnormX6`, `RG10UnormX12` (`LoweringInputs::padded_handles`) | 30, 28 as in the word | 21 for the two-channel form, bits 22-24 hold `010` |
| a storage image's, stored through a view of another format (`LoweringInputs::alias_handles`) | 29 | 16-19: which way it is stored, a number of the module's own; the rest 0 |
| `BGR10_XR_sRGB`, `BGRA10_XR_sRGB` (`LoweringInputs::xr_srgb_handles`) | 28, 29 and 30, and 31 for `BGR10_XR_sRGB` alone, which has no alpha | the word's bits 0-11 in bits 16-27 |
| two-plane, held as its planes (`LoweringInputs::two_plane_handles`) | 28 and 29 | 16: full range; 17-18: the matrix as the word's bits 14-15; 19-23: the shape |

The shape bits of a two-plane format: 19, its codes are bytes (else the high 10 bits of 16-bit
words); 20, its chroma plane holds a pair for each luma row (4:2:2, 4:4:4); 21, for each luma
column (4:4:4); 22, its texels read the codes themselves (`RGB*_2P`), not converted; 23, its
texels go through the sRGB curve (the `_sRGB` twins), which only a function lowered under
`two_plane_srgb` marks and tells.

A function lowered under `padded_handles` tests bit 30 set, bit 29 clear and bits 22-24 equal to
`010` before using an unsigned image for a padded plane. These are the blue channel's border
values. Neither plane has a blue channel. No ordinary border maps opaque black to one and opaque
white to zero. Bit 21, the green channel at opaque white, distinguishes `RG10UnormX12` from
`R10UnormX6` when sampling.

These two formats need the word more than the others: their image is an unsigned one, so an ID
that holds only the index (its high 32 bits 0) sends a `float` read, sample or write to an image
of another numeric type, whose result Vulkan leaves undefined. The shader cannot detect this: a
handle without marks is a format's that needs none, and nothing in it names the image's type. The
runtime does not read the IDs an argument buffer holds, so it reports nothing either. Write the
whole 64-bit `gpuResourceID`.

Each reader tests as many of the marks as the function's other handles make it:

- a two-plane reader tests bits 28-30 together, never bit 28 alone, which is the word's bit 12 in
  a handle of a format without alpha, and its format's shape bits with them (mask `0x7078_0000`,
  under `two_plane_srgb` `0x70f8_0000`);
- a 4:2:2 reader tests bit 29 alone, and bits 28-30 together, 29 set and the others clear, in a
  function lowered under `two_plane_handles` or `xr_srgb_handles`;
- an `RGB10A8_2P_XR10` reader tests bits 29 and 30, both set, and under `xr_srgb_handles` bit 28
  too, clear, as the format has alpha;
- the extended-range decode maps the codes of the remaining handles with bit 30 set, and under
  `xr_srgb_handles` takes the sRGB transfer where bits 28-30 are all set, of 16-bit fields where
  bit 31 is then clear.

A function lowered without `xr_srgb_handles` marks no `BGR10_XR_sRGB` texture: its handle keeps the
word's bits, bit 30 clear, and its reads answer the image's raw UNORM fields. It marks a
`BGRA10_XR_sRGB` texture as a `BGRA10_XR` one, and its reads leave out the transfer. The handle of element
5 over a full-range BT.601 surface:

| Format | Handle |
|---|---|
| `YCBCR10_420_2P` (505) | `0x3001_0005` |
| `RGB10_420_2P` (543) | `0x3041_0005` |
| `YCBCR8_420_2P` (500) | `0x3009_0005` |
| `RGB8_420_2P` (540) | `0x3049_0005` |
| `RGB8_444_2P` (542) | `0x3079_0005` |
| `YCBCR8_444_2P` (503) | `0x3039_0005` |
| `YCBCR10_420_2P_sRGB` (525) | `0x3081_0005` |
| `YCBCR8_420_2P_sRGB` (520) | `0x3089_0005` |
| `YCBCR8_444_2P_sRGB` (523) | `0x30b9_0005` |
| `YCBCR8_422_2P` (502) | `0x3019_0005` |
| `YCBCR10_422_2P` (506) | `0x3011_0005` |
| `YCBCR10_444_2P` (507) | `0x3031_0005` |
| `YCBCR8_422_2P_sRGB` (522) | `0x3099_0005` |
| `YCBCR10_422_2P_sRGB` (526) | `0x3091_0005` |
| `YCBCR10_444_2P_sRGB` (527) | `0x30b1_0005` |

## The texture buffer word

`metal2vulkan::metal::resource_word::TextureWord::of_texture_buffer(pixelFormat, width, usage)`:
the texture word of its format under each channel's own swizzle, whatever the swizzle it was made
with, which no word of a texture buffer carries: a function that applies it finds it by the ID's
index (`PushField::TexelSwizzles`, [API.md](API.md#5-the-interface) section 5). Where the format has a word layout,
bit 13 is set and bits 0-11 hold the layout's fields in place of the border texels; a read
through a sampler of such a texture buffer takes its format's border texels from its code. Every
other texture buffer's word is its texture word, border texels included:

| Bits | A format with a word layout | Any other format |
|---|---|---|
| 0-1 | the texels the last word holds past `width`, 0 to 3 | the border texels |
| 2-7 | its code, 1 to 39 (below) | the border texels |
| 8-9 | the base-2 logarithm of the texels one word holds, 0, 1 or 2 | the border texels |
| 10 | a texel is two words, the low word first | the border texels |
| 11 | it was made both to be read and to be written: `usage` holds `MTLTextureUsageShaderRead` and `MTLTextureUsageShaderWrite`, or is `MTLTextureUsageUnknown` (`metal::format::texel_buffer_read_write`) | the border texels |
| 12 | the format has no alpha | the format has no alpha |
| 13 | 1 | 0 |
| 14-15 | 0 | 0 |
| 16-31 | the `MTLPixelFormat` raw value | the `MTLPixelFormat` raw value |

A format has a word layout where it is a colour format whose Vulkan format Vulkan does not
require as a storage texel buffer (its mandatory format tables), or that has no Vulkan format of
its own, and the word carries its fields on every device (`metal::format::texel_buffer_words`),
so the word is the same on every device. A device holds a texture buffer of such a format as words
where it lacks the format's own Vulkan format, held directly, as a uniform texel buffer, a storage
texel buffer or a storage texel buffer written without a format, and, for a texture buffer made
both to be read and to be written (bit 11), as a storage texel buffer read without a format
(`metal::format::texel_buffer_form`): one answer per format and usage. A module holds those answers
for the profile it is compiled for, and tests a word's bit 13 and code, and its bit 11 where the two
answers differ for some format, only where its stage's `SpecKey::TexelBufferWords` is set (the
runtime's words twin). The view is then of `R32_UINT`, its
texels packed in the buffer's bytes as Metal lays them out: a texel of `b` bytes, `w` texels wide,
views `⌈w · b / 4⌉` words, and its width is the words times its texels per word, halved where a
texel is two words, less its padding. Elsewhere the view is of the format's own Vulkan format,
`w` texels, and the shader reads its width from it. The codes, from 1:
`A8Unorm`, `R8Unorm`, `R8Unorm_sRGB`, `R8Snorm`, `R8Uint`, `R8Sint`, `R16Unorm`, `R16Snorm`,
`R16Uint`, `R16Sint`, `R16Float`, `RG8Unorm`, `RG8Unorm_sRGB`, `RG8Snorm`, `RG8Uint`, `RG8Sint`,
`B5G6R5Unorm`, `A1BGR5Unorm`, `ABGR4Unorm`, `BGR5A1Unorm`, `RG16Unorm`, `RG16Snorm`, `RG16Uint`,
`RG16Sint`, `RG16Float`, `RGBA8Unorm_sRGB`, `BGRA8Unorm`, `BGRA8Unorm_sRGB`, `RGB10A2Unorm`,
`RGB10A2Uint`, `BGR10A2Unorm`, `RG11B10Float`, `RGB9E5Float`, `RGBA16Unorm`, `RGBA16Snorm`,
`BGR10_XR`, `BGR10_XR_sRGB`, `BGRA10_XR` and `BGRA10_XR_sRGB` (`metal::format::WORD_FORMATS`). A
format keeps its code. A texture buffer whose words overflow a `u32` has no word.

## The sampler word

`metal2vulkan::metal::sampler::SamplerWord::of(descriptor)`. Each field holds its
`MTLSamplerDescriptor` value's raw Metal value, so the default descriptor's word is 0. A `Cubic`
`minFilter` or `magFilter` (raw value 2) is the nearest filter's word:

| Bits | Field |
|---|---|
| 0 | `normalizedCoordinates` is false |
| 1 | `minFilter` is `Linear` |
| 2 | `magFilter` is `Linear` |
| 3-4 | `mipFilter` |
| 5-7, 8-10, 11-13 | `sAddressMode`, `tAddressMode`, `rAddressMode` |
| 14-15 | `borderColor` |
| 16-18 | `compareFunction` |
| 19-20 | `reductionMode` |
| 21 | `maxAnisotropy` is above 1 |
| 22-25 | the level a nearest mip filter reads at `lodMinClamp` |
| 26-29 | 15 less the level a nearest mip filter reads at `lodMaxClamp` |
| 30-31 | 0 |

The level a nearest mip filter reads at a clamp `c`: take `c` below 0 as 0, and below 64 truncate
it onto sixty-fourths of a level; if the result is 15 or more the level is 15; otherwise, with `L`
its whole levels and `q` its fraction, the level is `L + 1` where `q` is above one half, else `L`.
The LOD clamps themselves, `lodAverage` and the anisotropy's degree are not in the word: the
Vulkan sampler applies them.

## In-place reads

On a device without the attachment feedback loop, a fragment function may read a colour
attachment of its own pass at its own pixel through the attachment's input attachment (set 3,
[API.md](API.md) section 5), with nothing copied. The consumer says which reads do, per draw, in
the words it pushes; a guest's resource ID never holds these bits, and the translator reads them
only from the push:

- A texture slot the fragment function reads only at its own pixel
  (`StageInterface::in_place_textures`): the low word of the slot's pushed ID is

  ```text
  word = IN_PLACE | color << 24 | index      IN_PLACE = 1 << 31
  ```

  with `color` the colour attachment (0 to 7, below `IN_PLACE_COLORS`) whose input the slot's
  texel reads read, and `index` the texture's own index, which the slot's size, level and
  sample-count queries still read (bits 0 to 23). A consumer pushes it only for a texture whose
  image, first level and layer, format (held as itself, so its view's components are the
  attachment view's), identity components, 2D type and single sample are the attachment's, of a
  colour the pass renders as its own input attachment: every texel read of such a slot is a fetch at
  level 0 of its pixel, which is then the attachment's texel there.
  With bit 31 clear the word is the plain index, as everywhere else.
- A colour read (`[[color(n)]]`, `StageInterface::in_place_colors`): its pushed word
  (`PushField::FetchedColor`) is `IN_PLACE` alone, and the read takes colour `n`'s input; with bit
  31 clear the word is the element it reads, as without it.
- A 32-bit float shader blend (`ChannelWrite::FloatBlend`) always reads the destination directly
  through its input attachment or coherent tile image with no `PushField::FetchedColor` word. The
  consumer orders the read as for an in-place colour fetch (`StageInterface::in_place_colors`) and
  cannot substitute a sampled element.
  For an `RGB10A8_2P_XR10` read that needs its alpha input, push `IN_PLACE` for the colour.
  The second plane uses its own input binding with no `PushField::FetchedPlane` word.
  Both bindings must be below `IN_PLACE_COLORS`. A texture slot cannot select either plane.

`metal2vulkan::pipeline::in_place_word` computes the slot's word, and the test vectors below hold
it for the least, a middle and the greatest index and each colour.

## Test vectors

[`crates/metal2vulkan/tests/resource_words.tsv`](../crates/metal2vulkan/tests/resource_words.tsv)
holds one descriptor per line with its word, in tab-separated raw Metal values; its header names
the columns. A texture line is a pixel format and its four swizzle sources; a texture buffer line a
pixel format, a width and a usage (`MTLTextureUsage`'s raw value); a sampler line is every
`MTLSamplerDescriptor` field above, with `lodMinClamp` and `lodMaxClamp` as the float's IEEE-754
bits; a `ycbcr` line a two-plane YCbCr texture's pixel format, its four swizzle sources, its
surface's range (0 video, 1 full) and matrix (0 BT.601, 1 BT.709, 2 BT.2020), one line for each
range and matrix; an `inplace` line an index and a colour, with the low word of an in-place
slot's ID (In-place reads, above). Words are hexadecimal.

The translator's tests (`tests/resource_words.rs`) recompute every line's word and hold the file
equal to what the word functions generate, so a changed word changes the file. A guest's own
computation of the words checks itself against the same file.
