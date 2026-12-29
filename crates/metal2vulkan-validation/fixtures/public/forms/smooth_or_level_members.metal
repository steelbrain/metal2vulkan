// Owned fixture: a colour that a function constant sends between the vertices or from the first one
// alone, and two colour attachments read in raster order groups of their own.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

constant bool slopes [[function_constant(0)]];
constant bool keeps [[function_constant(1)]];
constant bool counts [[function_constant(2)]];
constant bool stays = !slopes;

struct Sent {
    float4 position [[position]];
    float4 sloped [[function_constant(slopes)]];
    float4 levelled [[flat, function_constant(stays)]];
    float side [[function_constant(counts)]];
    uint which [[flat, function_constant(counts)]];
};

struct Arrived {
    float4 levelled [[flat, function_constant(stays)]];
    uint which [[flat, function_constant(counts)]];
    float side [[function_constant(counts)]];
    float4 sloped [[function_constant(slopes)]];
};

// One triangle over 8 by 8 pixels. What slopes is the column in x and the row in y, and what does not
// is what the vertex sent, each in hundreds of the instance.
vertex Sent sends_either(uint v [[vertex_id]], uint instance [[instance_id]]) {
    Sent sent;
    float2 corner = float2(v == 1 ? 16.0f : 0.0f, v == 2 ? 16.0f : 0.0f);
    float hundreds = float(instance) * 100.0f;
    sent.position = float4(corner.x / 4.0f - 1.0f, 1.0f - corner.y / 4.0f, 0.0f, 1.0f);
    if (slopes) { sent.sloped = float4(corner + hundreds, 20.0f + corner.x, 40.0f + corner.y); }
    if (stays) { sent.levelled = float4(float(v) + 3.0f, float(v) + 5.0f, hundreds, 7.0f); }
    if (counts) {
        sent.side = corner.x + corner.y;
        sent.which = instance * 3 + v;
    }
    return sent;
}

struct Left {
    float4 first [[color(0)]];
    float second [[color(1), function_constant(counts)]];
};
fragment Left takes_either(Arrived in [[stage_in]],
                           float4 before [[color(0), raster_order_group(0), function_constant(keeps)]],
                           float count [[color(1), raster_order_group(1), function_constant(counts)]]) {
    float4 colour = floor(slopes ? in.sloped : in.levelled);
    Left left;
    if (keeps) { colour += before * 0.5f; }
    left.first = colour;
    if (counts) { left.second = count * 2.0f + float(in.which) + (in.side > 8.5f ? 0.5f : 0.0f); }
    return left;
}
