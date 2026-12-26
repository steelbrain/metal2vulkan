#include <metal_stdlib>
using namespace metal;

constant bool gate [[function_constant(0)]];

struct Block { half4 one [[color(0)]]; half4 two [[color(1)]]; };
struct Own { half4 tint [[raster_order_group(0)]]; float far [[raster_order_group(0)]]; ushort2 count [[raster_order_group(1)]]; };
struct Item { uint word; float4 row; };

// A tile's colours behind the constant.
kernel void gated_tile(imageblock<Block, imageblock_layout_implicit> block [[function_constant(gate)]],
                       ushort2 place [[thread_position_in_threadgroup]]) {
    if (gate) {
        Block held = block.read(place);
        held.one += 0.25h;
        block.write(held, place);
    }
}

kernel void unused_tile(imageblock<Block, imageblock_layout_implicit> block,
                        device uint *out [[buffer(0)]],
                        ushort2 place [[thread_position_in_threadgroup]]) {
    if (all(place == 0)) { out[0] = 0x1234; }
}

// A kernel's own block behind the constant.
kernel void gated_block(imageblock<Own> block [[function_constant(gate)]],
                        device float4 *out [[buffer(0)]],
                        ushort2 place [[thread_position_in_threadgroup]]) {
    float4 shown = float4(place.x, place.y, 0, 0);
    if (gate) {
        threadgroup_imageblock Own *cell = block.data(place);
        cell->tint = half4(place.x);
        cell->far = place.y;
        cell->count = place + 1;
        Own back = *cell;
        shown = float4(back.tint.x, back.far, back.count.x, back.count.y);
    }
    out[place.y * 4 + place.x] = shown;
}

struct Held { Own own [[imageblock_data]]; };
struct Placed { float4 position [[position]]; };
vertex Placed corner_vertex(uint n [[vertex_id]]) {
    return {float4(n == 1 ? 3.0 : -1.0, n == 2 ? 3.0 : -1.0, 0.5, 1.0)};
}
fragment Held block_written(Placed placed [[stage_in]]) {
    Held held; held.own.tint = half4(0.5h, 0.25h, 0.75h, 1.0h); held.own.far = placed.position.x; held.own.count = 3; return held;
}
fragment float4 unused_block(Placed placed [[stage_in]], Own own [[imageblock_data]]) { return float4(0.5, 0.75, 0.25, 1.0); }
fragment float4 tile_memory(Placed placed [[stage_in]],
                            threadgroup Item *items [[threadgroup(0), function_constant(gate)]],
                            threadgroup Item &one [[threadgroup(1)]]) {
    return gate ? items[0].row + one.row : one.row;
}
kernel void tile_memory_set(threadgroup Item *items [[threadgroup(0)]], threadgroup Item &one [[threadgroup(1)]],
                            ushort2 place [[thread_position_in_threadgroup]]) {
    if (all(place == 0)) { items[0].row = float4(0.25); one.row = float4(0.5); }
}

struct Four { half4 a [[color(0)]]; half4 b [[color(1)]]; half2 c [[color(2)]]; half d [[color(3)]]; };
struct Six { half4 a [[color(0)]]; half4 b [[color(1)]]; half2 c [[color(2)]]; half d [[color(3)]]; half4 e [[color(4)]]; half f [[color(5)]]; };
// Turns the colours of a tile round, one place each.
kernel void four_colors(imageblock<Four, imageblock_layout_implicit> block, ushort2 place [[thread_position_in_threadgroup]]) {
    Four held = block.read(place);
    block.write({held.b, held.a + 0.25h, half2(held.d), held.c.y}, place);
}
kernel void six_colors(imageblock<Six, imageblock_layout_implicit> block, ushort2 place [[thread_position_in_threadgroup]]) {
    Six held = block.read(place);
    block.write({held.b, held.a + 0.25h, half2(held.d), held.f, half4(held.e.wzyx), held.c.y}, place);
}

struct FourOrdered {
    half4 a [[raster_order_group(0)]]; float b [[raster_order_group(0)]];
    ushort2 c [[raster_order_group(1)]]; half2 d [[raster_order_group(2)]];
};
struct FiveOrdered {
    half4 a [[raster_order_group(0)]]; float b [[raster_order_group(0)]];
    ushort2 c [[raster_order_group(1)]]; half2 d [[raster_order_group(2)]]; uint e [[raster_order_group(1)]];
};
struct FiveHeld { FiveOrdered own [[imageblock_data]]; };
struct FourHeld { FourOrdered own [[imageblock_data]]; };
// A block of five members and one of four, each written by a draw and read by the next.
fragment FiveHeld five_written(Placed placed [[stage_in]]) {
    ushort2 place = ushort2(placed.position.xy);
    return {{half4(place.x, place.y, 1, 2), float(10 * place.x), place + 20, half2(place) + 30, 40u * place.y}};
}
fragment float4 five_read(Placed placed [[stage_in]], FiveOrdered own [[imageblock_data]]) {
    return float4(own.a) + float4(own.b, float2(own.c), own.e) + float4(0, 0, float2(own.d));
}
fragment FourHeld four_written(Placed placed [[stage_in]]) {
    ushort2 place = ushort2(placed.position.xy);
    return {{half4(place.x, place.y, 1, 2), float(10 * place.x), place + 20, half2(place) + 30}};
}
fragment float4 four_read(Placed placed [[stage_in]], FourOrdered own [[imageblock_data]]) {
    return float4(own.a) + float4(own.b, float2(own.c), 0) + float4(0, 0, float2(own.d));
}
