// `open_gl.h`'s program in a module that states what Apple's OpenGL front end states of an assembly
// program: its own language, and fast math both disabled and enabled.
//
// air-language: OpenGL Program 1.0.0
// air-compile-option: air.compile.fast_math_disable
#include "open_gl.h"

// A product of `half`s with no other use: under fast math Metal may store it in a 32-bit float
// attachment as the `float` it was before it is rounded, without fast math as the `half` it is.
fragment half4 gl_halves(Shown in [[stage_in]], UNIFORMS) {
    return half4(in.tint) * half4(uniforms[5]);
}
