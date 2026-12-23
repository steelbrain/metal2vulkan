//! A minimal repro for `vkCmdDrawIndirect` of a tessellated draw of more than one instance whose
//! evaluation shader runs on another instance's control points. It loads the system's Vulkan loader
//! and takes the first physical device the loader lists.
//!
//! A draw of 3 patches of one control point each, from first vertex 1, of 1 and then 8 instances,
//! every tessellation level 1, with rasterizer discard, 8 times each with `vkCmdDraw` and with
//! `vkCmdDrawIndirect` of the same `VkDrawIndirectCommand`, which the host writes. The vertex shader
//! hands on `gl_VertexIndex` and `gl_InstanceIndex`, and the evaluation shader counts its
//! invocations under the pair its patch's control point carries. Right is a count at every
//! instance's vertices 1 to 3 and nowhere else. It prints how many draws of each form are wrong,
//! and exits 1 where any is.
//!
//! On an Apple M3 Max under KosmicKrisp (Mesa 26.3.1) `vkCmdDraw` is right in every round, and
//! `vkCmdDrawIndirect` of one instance; of several, patches of the later instances run on an
//! earlier one's control points in some rounds or all. By the driver's source, read and not
//! instrumented: it runs the vertex and control shaders in compute, and for an indirect draw gives
//! their thread counts as threadgroup counts (`libkk_tess_setup_indirect`,
//! src/kosmickrisp/libkk/kk_tessellation.cl), so invocations past an instance's vertices write over
//! the next instance's.

#[cfg(any(target_os = "linux", target_os = "macos", windows))]
fn main() -> Result<std::process::ExitCode, Box<dyn std::error::Error>> {
    Ok(match repro::main()? {
        true => std::process::ExitCode::SUCCESS,
        false => std::process::ExitCode::FAILURE,
    })
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
fn main() -> std::process::ExitCode {
    eprintln!("indirect_patch_instances_repro runs on Linux, macOS and Windows alone");
    std::process::ExitCode::from(2)
}

#[cfg(any(target_os = "linux", target_os = "macos", windows))]
mod repro {
    use ash::vk;
    use std::error::Error;

    type Result<T> = std::result::Result<T, Box<dyn Error>>;

    // The shaders, as glslang 16.6.0 compiles them (`glslangValidator -V --target-env vulkan1.3`).

    /// ```glsl
    /// #version 450
    /// layout(location = 0) out uvec2 v;
    /// void main() { v = uvec2(gl_VertexIndex, gl_InstanceIndex); }
    /// ```
    const VERT: [u32; 129] = [
        0x07230203, 0x00010600, 0x0008000b, 0x00000013, 0x00000000, 0x00020011, 0x00000001,
        0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e,
        0x00000000, 0x00000001, 0x0008000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000,
        0x00000009, 0x0000000c, 0x0000000f, 0x00030003, 0x00000002, 0x000001c2, 0x00040005,
        0x00000004, 0x6e69616d, 0x00000000, 0x00030005, 0x00000009, 0x00000076, 0x00060005,
        0x0000000c, 0x565f6c67, 0x65747265, 0x646e4978, 0x00007865, 0x00070005, 0x0000000f,
        0x495f6c67, 0x6174736e, 0x4965636e, 0x7865646e, 0x00000000, 0x00040047, 0x00000009,
        0x0000001e, 0x00000000, 0x00040047, 0x0000000c, 0x0000000b, 0x0000002a, 0x00040047,
        0x0000000f, 0x0000000b, 0x0000002b, 0x00020013, 0x00000002, 0x00030021, 0x00000003,
        0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000, 0x00040017, 0x00000007,
        0x00000006, 0x00000002, 0x00040020, 0x00000008, 0x00000003, 0x00000007, 0x0004003b,
        0x00000008, 0x00000009, 0x00000003, 0x00040015, 0x0000000a, 0x00000020, 0x00000001,
        0x00040020, 0x0000000b, 0x00000001, 0x0000000a, 0x0004003b, 0x0000000b, 0x0000000c,
        0x00000001, 0x0004003b, 0x0000000b, 0x0000000f, 0x00000001, 0x00050036, 0x00000002,
        0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003d, 0x0000000a,
        0x0000000d, 0x0000000c, 0x0004007c, 0x00000006, 0x0000000e, 0x0000000d, 0x0004003d,
        0x0000000a, 0x00000010, 0x0000000f, 0x0004007c, 0x00000006, 0x00000011, 0x00000010,
        0x00050050, 0x00000007, 0x00000012, 0x0000000e, 0x00000011, 0x0003003e, 0x00000009,
        0x00000012, 0x000100fd, 0x00010038,
    ];

    /// ```glsl
    /// #version 450
    /// layout(vertices = 1) out;
    /// layout(location = 0) in uvec2 v[];
    /// layout(location = 0) out uvec2 tv[];
    /// void main() {
    ///     tv[gl_InvocationID] = v[gl_InvocationID];
    ///     gl_TessLevelOuter[0] = 1.0;
    ///     gl_TessLevelOuter[1] = 1.0;
    ///     gl_TessLevelOuter[2] = 1.0;
    ///     gl_TessLevelInner[0] = 1.0;
    /// }
    /// ```
    const TESC: [u32; 275] = [
        0x07230203, 0x00010600, 0x0008000b, 0x0000002c, 0x00000000, 0x00020011, 0x00000003,
        0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e,
        0x00000000, 0x00000001, 0x000a000f, 0x00000001, 0x00000004, 0x6e69616d, 0x00000000,
        0x0000000b, 0x0000000e, 0x00000013, 0x0000001e, 0x0000002a, 0x00040010, 0x00000004,
        0x0000001a, 0x00000001, 0x00030003, 0x00000002, 0x000001c2, 0x00040005, 0x00000004,
        0x6e69616d, 0x00000000, 0x00030005, 0x0000000b, 0x00007674, 0x00060005, 0x0000000e,
        0x495f6c67, 0x636f766e, 0x6f697461, 0x0044496e, 0x00030005, 0x00000013, 0x00000076,
        0x00070005, 0x0000001e, 0x545f6c67, 0x4c737365, 0x6c657665, 0x6574754f, 0x00000072,
        0x00070005, 0x0000002a, 0x545f6c67, 0x4c737365, 0x6c657665, 0x656e6e49, 0x00000072,
        0x00040047, 0x0000000b, 0x0000001e, 0x00000000, 0x00040047, 0x0000000e, 0x0000000b,
        0x00000008, 0x00040047, 0x00000013, 0x0000001e, 0x00000000, 0x00040047, 0x0000001e,
        0x0000000b, 0x0000000b, 0x00030047, 0x0000001e, 0x0000000f, 0x00040047, 0x0000002a,
        0x0000000b, 0x0000000c, 0x00030047, 0x0000002a, 0x0000000f, 0x00020013, 0x00000002,
        0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000,
        0x00040017, 0x00000007, 0x00000006, 0x00000002, 0x0004002b, 0x00000006, 0x00000008,
        0x00000001, 0x0004001c, 0x00000009, 0x00000007, 0x00000008, 0x00040020, 0x0000000a,
        0x00000003, 0x00000009, 0x0004003b, 0x0000000a, 0x0000000b, 0x00000003, 0x00040015,
        0x0000000c, 0x00000020, 0x00000001, 0x00040020, 0x0000000d, 0x00000001, 0x0000000c,
        0x0004003b, 0x0000000d, 0x0000000e, 0x00000001, 0x0004002b, 0x00000006, 0x00000010,
        0x00000020, 0x0004001c, 0x00000011, 0x00000007, 0x00000010, 0x00040020, 0x00000012,
        0x00000001, 0x00000011, 0x0004003b, 0x00000012, 0x00000013, 0x00000001, 0x00040020,
        0x00000015, 0x00000001, 0x00000007, 0x00040020, 0x00000018, 0x00000003, 0x00000007,
        0x00030016, 0x0000001a, 0x00000020, 0x0004002b, 0x00000006, 0x0000001b, 0x00000004,
        0x0004001c, 0x0000001c, 0x0000001a, 0x0000001b, 0x00040020, 0x0000001d, 0x00000003,
        0x0000001c, 0x0004003b, 0x0000001d, 0x0000001e, 0x00000003, 0x0004002b, 0x0000000c,
        0x0000001f, 0x00000000, 0x0004002b, 0x0000001a, 0x00000020, 0x3f800000, 0x00040020,
        0x00000021, 0x00000003, 0x0000001a, 0x0004002b, 0x0000000c, 0x00000023, 0x00000001,
        0x0004002b, 0x0000000c, 0x00000025, 0x00000002, 0x0004002b, 0x00000006, 0x00000027,
        0x00000002, 0x0004001c, 0x00000028, 0x0000001a, 0x00000027, 0x00040020, 0x00000029,
        0x00000003, 0x00000028, 0x0004003b, 0x00000029, 0x0000002a, 0x00000003, 0x00050036,
        0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003d,
        0x0000000c, 0x0000000f, 0x0000000e, 0x0004003d, 0x0000000c, 0x00000014, 0x0000000e,
        0x00050041, 0x00000015, 0x00000016, 0x00000013, 0x00000014, 0x0004003d, 0x00000007,
        0x00000017, 0x00000016, 0x00050041, 0x00000018, 0x00000019, 0x0000000b, 0x0000000f,
        0x0003003e, 0x00000019, 0x00000017, 0x00050041, 0x00000021, 0x00000022, 0x0000001e,
        0x0000001f, 0x0003003e, 0x00000022, 0x00000020, 0x00050041, 0x00000021, 0x00000024,
        0x0000001e, 0x00000023, 0x0003003e, 0x00000024, 0x00000020, 0x00050041, 0x00000021,
        0x00000026, 0x0000001e, 0x00000025, 0x0003003e, 0x00000026, 0x00000020, 0x00050041,
        0x00000021, 0x0000002b, 0x0000002a, 0x0000001f, 0x0003003e, 0x0000002b, 0x00000020,
        0x000100fd, 0x00010038,
    ];

    /// ```glsl
    /// #version 450
    /// layout(triangles, equal_spacing, ccw) in;
    /// layout(location = 0) in uvec2 tv[];
    /// layout(std430, set = 0, binding = 0) buffer Out { uint hits[16 * 32]; uint other; };
    /// void main() {
    ///     uint vertex_ = tv[0].x, inst = tv[0].y;
    ///     if (vertex_ < 32u && inst < 16u)
    ///         atomicAdd(hits[inst * 32u + vertex_], 1u);
    ///     else
    ///         atomicAdd(other, 1u);
    ///     gl_Position = vec4(0.0);
    /// }
    /// ```
    const TESE: [u32; 416] = [
        0x07230203, 0x00010600, 0x0008000b, 0x0000003b, 0x00000000, 0x00020011, 0x00000003,
        0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e,
        0x00000000, 0x00000001, 0x0008000f, 0x00000002, 0x00000004, 0x6e69616d, 0x00000000,
        0x0000000d, 0x00000025, 0x00000036, 0x00030010, 0x00000004, 0x00000016, 0x00030010,
        0x00000004, 0x00000001, 0x00030010, 0x00000004, 0x00000005, 0x00030003, 0x00000002,
        0x000001c2, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00040005, 0x00000008,
        0x74726576, 0x005f7865, 0x00030005, 0x0000000d, 0x00007674, 0x00040005, 0x00000014,
        0x74736e69, 0x00000000, 0x00030005, 0x00000023, 0x0074754f, 0x00050006, 0x00000023,
        0x00000000, 0x73746968, 0x00000000, 0x00050006, 0x00000023, 0x00000001, 0x6568746f,
        0x00000072, 0x00030005, 0x00000025, 0x00000000, 0x00060005, 0x00000034, 0x505f6c67,
        0x65567265, 0x78657472, 0x00000000, 0x00060006, 0x00000034, 0x00000000, 0x505f6c67,
        0x7469736f, 0x006e6f69, 0x00070006, 0x00000034, 0x00000001, 0x505f6c67, 0x746e696f,
        0x657a6953, 0x00000000, 0x00070006, 0x00000034, 0x00000002, 0x435f6c67, 0x4470696c,
        0x61747369, 0x0065636e, 0x00070006, 0x00000034, 0x00000003, 0x435f6c67, 0x446c6c75,
        0x61747369, 0x0065636e, 0x00030005, 0x00000036, 0x00000000, 0x00040047, 0x0000000d,
        0x0000001e, 0x00000000, 0x00040047, 0x00000022, 0x00000006, 0x00000004, 0x00030047,
        0x00000023, 0x00000002, 0x00050048, 0x00000023, 0x00000000, 0x00000023, 0x00000000,
        0x00050048, 0x00000023, 0x00000001, 0x00000023, 0x00000800, 0x00040047, 0x00000025,
        0x00000021, 0x00000000, 0x00040047, 0x00000025, 0x00000022, 0x00000000, 0x00030047,
        0x00000034, 0x00000002, 0x00050048, 0x00000034, 0x00000000, 0x0000000b, 0x00000000,
        0x00050048, 0x00000034, 0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x00000034,
        0x00000002, 0x0000000b, 0x00000003, 0x00050048, 0x00000034, 0x00000003, 0x0000000b,
        0x00000004, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00040015,
        0x00000006, 0x00000020, 0x00000000, 0x00040020, 0x00000007, 0x00000007, 0x00000006,
        0x00040017, 0x00000009, 0x00000006, 0x00000002, 0x0004002b, 0x00000006, 0x0000000a,
        0x00000020, 0x0004001c, 0x0000000b, 0x00000009, 0x0000000a, 0x00040020, 0x0000000c,
        0x00000001, 0x0000000b, 0x0004003b, 0x0000000c, 0x0000000d, 0x00000001, 0x00040015,
        0x0000000e, 0x00000020, 0x00000001, 0x0004002b, 0x0000000e, 0x0000000f, 0x00000000,
        0x0004002b, 0x00000006, 0x00000010, 0x00000000, 0x00040020, 0x00000011, 0x00000001,
        0x00000006, 0x0004002b, 0x00000006, 0x00000015, 0x00000001, 0x00020014, 0x00000019,
        0x0004002b, 0x00000006, 0x0000001c, 0x00000010, 0x0004002b, 0x00000006, 0x00000021,
        0x00000200, 0x0004001c, 0x00000022, 0x00000006, 0x00000021, 0x0004001e, 0x00000023,
        0x00000022, 0x00000006, 0x00040020, 0x00000024, 0x0000000c, 0x00000023, 0x0004003b,
        0x00000024, 0x00000025, 0x0000000c, 0x00040020, 0x0000002a, 0x0000000c, 0x00000006,
        0x0004002b, 0x0000000e, 0x0000002e, 0x00000001, 0x00030016, 0x00000031, 0x00000020,
        0x00040017, 0x00000032, 0x00000031, 0x00000004, 0x0004001c, 0x00000033, 0x00000031,
        0x00000015, 0x0006001e, 0x00000034, 0x00000032, 0x00000031, 0x00000033, 0x00000033,
        0x00040020, 0x00000035, 0x00000003, 0x00000034, 0x0004003b, 0x00000035, 0x00000036,
        0x00000003, 0x0004002b, 0x00000031, 0x00000037, 0x00000000, 0x0007002c, 0x00000032,
        0x00000038, 0x00000037, 0x00000037, 0x00000037, 0x00000037, 0x00040020, 0x00000039,
        0x00000003, 0x00000032, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003,
        0x000200f8, 0x00000005, 0x0004003b, 0x00000007, 0x00000008, 0x00000007, 0x0004003b,
        0x00000007, 0x00000014, 0x00000007, 0x00060041, 0x00000011, 0x00000012, 0x0000000d,
        0x0000000f, 0x00000010, 0x0004003d, 0x00000006, 0x00000013, 0x00000012, 0x0003003e,
        0x00000008, 0x00000013, 0x00060041, 0x00000011, 0x00000016, 0x0000000d, 0x0000000f,
        0x00000015, 0x0004003d, 0x00000006, 0x00000017, 0x00000016, 0x0003003e, 0x00000014,
        0x00000017, 0x0004003d, 0x00000006, 0x00000018, 0x00000008, 0x000500b0, 0x00000019,
        0x0000001a, 0x00000018, 0x0000000a, 0x0004003d, 0x00000006, 0x0000001b, 0x00000014,
        0x000500b0, 0x00000019, 0x0000001d, 0x0000001b, 0x0000001c, 0x000500a7, 0x00000019,
        0x0000001e, 0x0000001a, 0x0000001d, 0x000300f7, 0x00000020, 0x00000000, 0x000400fa,
        0x0000001e, 0x0000001f, 0x0000002d, 0x000200f8, 0x0000001f, 0x0004003d, 0x00000006,
        0x00000026, 0x00000014, 0x00050084, 0x00000006, 0x00000027, 0x00000026, 0x0000000a,
        0x0004003d, 0x00000006, 0x00000028, 0x00000008, 0x00050080, 0x00000006, 0x00000029,
        0x00000027, 0x00000028, 0x00060041, 0x0000002a, 0x0000002b, 0x00000025, 0x0000000f,
        0x00000029, 0x000700ea, 0x00000006, 0x0000002c, 0x0000002b, 0x00000015, 0x00000010,
        0x00000015, 0x000200f9, 0x00000020, 0x000200f8, 0x0000002d, 0x00050041, 0x0000002a,
        0x0000002f, 0x00000025, 0x0000002e, 0x000700ea, 0x00000006, 0x00000030, 0x0000002f,
        0x00000015, 0x00000010, 0x00000015, 0x000200f9, 0x00000020, 0x000200f8, 0x00000020,
        0x00050041, 0x00000039, 0x0000003a, 0x00000036, 0x0000000f, 0x0003003e, 0x0000003a,
        0x00000038, 0x000100fd, 0x00010038,
    ];

    const PATCHES: usize = 3;
    const FIRST_VERTEX: usize = 1;
    const MOST_INSTANCES: usize = 16;
    const MOST_VERTICES: usize = 32;
    const WORDS: usize = MOST_INSTANCES * MOST_VERTICES + 1;
    const ROUNDS: u32 = 8;

    struct Gpu {
        device: ash::Device,
        memory: vk::PhysicalDeviceMemoryProperties,
    }

    impl Gpu {
        /// A buffer of `words` words and their place in the host's memory.
        fn buffer(
            &self,
            words: usize,
            usage: vk::BufferUsageFlags,
        ) -> Result<(vk::Buffer, *mut u32)> {
            let info = vk::BufferCreateInfo::default()
                .size(4 * words as u64)
                .usage(usage);
            let want =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            // SAFETY: the infos live through their calls, the memory is of a type the buffer takes,
            // and what is made lives until the process ends.
            unsafe {
                let buffer = self.device.create_buffer(&info, None)?;
                let needs = self.device.get_buffer_memory_requirements(buffer);
                let ty = (0u32..)
                    .zip(self.memory.memory_types_as_slice())
                    .find(|(i, ty)| {
                        needs.memory_type_bits >> i & 1 != 0 && ty.property_flags.contains(want)
                    })
                    .ok_or("no memory type")?
                    .0;
                let info = vk::MemoryAllocateInfo::default()
                    .allocation_size(needs.size)
                    .memory_type_index(ty);
                let memory = self.device.allocate_memory(&info, None)?;
                self.device.bind_buffer_memory(buffer, memory, 0)?;
                let flags = vk::MemoryMapFlags::empty();
                let place = (self.device).map_memory(memory, 0, vk::WHOLE_SIZE, flags)?;
                Ok((buffer, place.cast()))
            }
        }

        fn pipeline(&self, layout: vk::PipelineLayout) -> Result<vk::Pipeline> {
            let module = |code: &[u32]| {
                let info = vk::ShaderModuleCreateInfo::default().code(code);
                // SAFETY: the words are a module glslang made, whose capabilities `main` enables.
                unsafe { self.device.create_shader_module(&info, None) }
            };
            let stage = |stage, module| {
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(stage)
                    .module(module)
                    .name(c"main")
            };
            let stages = [
                stage(vk::ShaderStageFlags::VERTEX, module(&VERT)?),
                stage(vk::ShaderStageFlags::TESSELLATION_CONTROL, module(&TESC)?),
                stage(
                    vk::ShaderStageFlags::TESSELLATION_EVALUATION,
                    module(&TESE)?,
                ),
            ];
            let vertex = vk::PipelineVertexInputStateCreateInfo::default();
            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::PATCH_LIST);
            let patches =
                vk::PipelineTessellationStateCreateInfo::default().patch_control_points(1);
            let raster = vk::PipelineRasterizationStateCreateInfo::default()
                .rasterizer_discard_enable(true)
                .line_width(1.0);
            let mut rendering = vk::PipelineRenderingCreateInfo::default();
            let info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex)
                .input_assembly_state(&assembly)
                .tessellation_state(&patches)
                .rasterization_state(&raster)
                .layout(layout)
                .push_next(&mut rendering);
            let none = vk::PipelineCache::null();
            // SAFETY: the infos live through the call, and the layout holds the evaluation
            // shader's one binding.
            let made = unsafe { self.device.create_graphics_pipelines(none, &[info], None) };
            Ok(made.map_err(|(_, error)| error)?[0])
        }
    }

    /// Whether `hits` counts every instance's vertices of the draw and nothing else.
    fn right(hits: &[u32], instances: usize) -> bool {
        let drawn = FIRST_VERTEX..FIRST_VERTEX + PATCHES;
        (hits.iter().enumerate()).all(|(at, &count)| {
            let (instance, vertex) = (at / MOST_VERTICES, at % MOST_VERTICES);
            (count != 0) == (instance < instances && drawn.contains(&vertex))
        })
    }

    /// Runs every round of every form, and answers whether every draw was right.
    pub(crate) fn main() -> Result<bool> {
        // SAFETY: the loader is the system's Vulkan loader, kept for the process.
        let entry = unsafe { ash::Entry::load()? };
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let names = [ash::khr::portability_enumeration::NAME.as_ptr()];
        let info = vk::InstanceCreateInfo::default()
            .application_info(&app)
            .enabled_extension_names(&names)
            .flags(vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR);
        // SAFETY: the infos live through their calls, and what is made lives until the process
        // ends.
        let (instance, physical) = unsafe {
            let instance = entry.create_instance(&info, None)?;
            let physical = instance.enumerate_physical_devices()?;
            (instance, *physical.first().ok_or("no device")?)
        };
        let mut driver = vk::PhysicalDeviceDriverProperties::default();
        let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
        // SAFETY: `physical` is `instance`'s, and the chain lives through the call.
        unsafe { instance.get_physical_device_properties2(physical, &mut properties) };
        let properties = properties.properties;
        println!(
            "device {} ({:04x}:{:04x}), driver {} {} ({:#x})",
            properties.device_name_as_c_str()?.to_string_lossy(),
            properties.vendor_id,
            properties.device_id,
            driver.driver_name_as_c_str()?.to_string_lossy(),
            driver.driver_info_as_c_str()?.to_string_lossy(),
            properties.driver_version,
        );
        // Queue family 0 is taken to run graphics.
        let queues = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.0])];
        let mut thirteen = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true);
        let features = vk::PhysicalDeviceFeatures::default()
            .tessellation_shader(true)
            .vertex_pipeline_stores_and_atomics(true);
        // A device that lists the portability subset has to be made with it.
        let subset = ash::khr::portability_subset::NAME;
        // SAFETY: `physical` is `instance`'s.
        let listed = unsafe { instance.enumerate_device_extension_properties(physical)? };
        let names: Vec<_> = (listed.iter())
            .any(|listed| listed.extension_name_as_c_str() == Ok(subset))
            .then_some(subset.as_ptr())
            .into_iter()
            .collect();
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&names)
            .enabled_features(&features)
            .push_next(&mut thirteen);
        // SAFETY: as above.
        let gpu = unsafe {
            Gpu {
                device: instance.create_device(physical, &info, None)?,
                memory: instance.get_physical_device_memory_properties(physical),
            }
        };
        let device = &gpu.device;
        let (out, hits) = gpu.buffer(WORDS, vk::BufferUsageFlags::STORAGE_BUFFER)?;
        let (arguments, command) = gpu.buffer(4, vk::BufferUsageFlags::INDIRECT_BUFFER)?;
        let binding = [vk::DescriptorSetLayoutBinding::default()
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::TESSELLATION_EVALUATION)];
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)];
        // SAFETY: as above; the write names the set's one binding and a buffer that holds what the
        // shader declares.
        let (queue, set, layout, commands) = unsafe {
            let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding);
            let sets = [device.create_descriptor_set_layout(&info, None)?];
            let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&sets);
            let layout = device.create_pipeline_layout(&info, None)?;
            let info = vk::DescriptorPoolCreateInfo::default()
                .max_sets(1)
                .pool_sizes(&sizes);
            let info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(device.create_descriptor_pool(&info, None)?)
                .set_layouts(&sets);
            let set = device.allocate_descriptor_sets(&info)?[0];
            let whole = [vk::DescriptorBufferInfo::default()
                .buffer(out)
                .range(vk::WHOLE_SIZE)];
            let write = vk::WriteDescriptorSet::default()
                .dst_set(set)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&whole);
            device.update_descriptor_sets(&[write], &[]);
            let pool = vk::CommandPoolCreateInfo::default()
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            let info = vk::CommandBufferAllocateInfo::default()
                .command_pool(device.create_command_pool(&pool, None)?)
                .command_buffer_count(1);
            let commands = device.allocate_command_buffers(&info)?;
            (device.get_device_queue(0, 0), set, layout, commands)
        };
        let pipeline = gpu.pipeline(layout)?;
        let recorded = commands[0];
        let mut every = true;
        for instances in [1, 8] {
            let words = [PATCHES, instances, FIRST_VERTEX, 0].map(|word| word as u32);
            // SAFETY: the buffer holds four words, and no work reaches it.
            unsafe { command.copy_from_nonoverlapping(words.as_ptr(), 4) };
            for indirect in [false, true] {
                let mut wrong = 0;
                for _ in 0..ROUNDS {
                    let begin = vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                    let area = vk::Rect2D::default().extent(vk::Extent2D {
                        width: 1,
                        height: 1,
                    });
                    let rendering = vk::RenderingInfo::default()
                        .render_area(area)
                        .layer_count(1);
                    let host = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::HOST_READ);
                    let submit = [vk::SubmitInfo::default().command_buffers(&commands)];
                    let graphics = vk::PipelineBindPoint::GRAPHICS;
                    // SAFETY: the command buffer is recorded and waited for before the next, the
                    // host reads and writes the buffers while no work reaches them, and the set,
                    // the pipeline and the arguments are the ones made above.
                    let counted = unsafe {
                        hits.write_bytes(0, WORDS);
                        device.begin_command_buffer(recorded, &begin)?;
                        device.cmd_begin_rendering(recorded, &rendering);
                        device.cmd_bind_pipeline(recorded, graphics, pipeline);
                        device.cmd_bind_descriptor_sets(recorded, graphics, layout, 0, &[set], &[]);
                        match indirect {
                            true => device.cmd_draw_indirect(recorded, arguments, 0, 1, 16),
                            false => {
                                let [vertices, instances, first, base] = words;
                                device.cmd_draw(recorded, vertices, instances, first, base);
                            }
                        }
                        device.cmd_end_rendering(recorded);
                        device.cmd_pipeline_barrier(
                            recorded,
                            vk::PipelineStageFlags::ALL_GRAPHICS,
                            vk::PipelineStageFlags::HOST,
                            vk::DependencyFlags::empty(),
                            &[host],
                            &[],
                            &[],
                        );
                        device.end_command_buffer(recorded)?;
                        device.queue_submit(queue, &submit, vk::Fence::null())?;
                        device.queue_wait_idle(queue)?;
                        std::slice::from_raw_parts(hits, WORDS)
                    };
                    wrong += u32::from(!right(counted, instances));
                }
                let form = match indirect {
                    true => "vkCmdDrawIndirect",
                    false => "vkCmdDraw",
                };
                println!("{form} of {instances} instance(s): {wrong} of {ROUNDS} draws wrong");
                every &= wrong == 0;
            }
        }
        Ok(every)
    }
}
