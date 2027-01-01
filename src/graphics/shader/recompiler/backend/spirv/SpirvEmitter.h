#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SPIRVEMITTER_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SPIRVEMITTER_H_

#include "common/common.h"
#include "common/stringUtils.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <vector>

namespace Libs::Graphics::ShaderRecompiler::Spirv {

// Host device capabilities and user options that change the emitted SPIR-V. Built once per device.
struct Profile {
	bool maintenance8         = false; // Dynamic texel offsets on image samples.
	bool native_float_min_max = false; // NMin/NMax give the guest's NaN and signed-zero results.
	// OpReadClockKHR Device tick in picoseconds; 0 without shaderDeviceClock.
	uint32_t device_clock_period_ps = 0;
	// Storage buffer elements past the descriptor range, to the byte, read zero and drop writes.
	bool robust_buffer_access = false;
	// 8 and 8_8 sRGB textures sample through sRGB views; without one the shader decodes them.
	bool r8_srgb_views   = false;
	bool r8g8_srgb_views = false;
	// Native float ops: NaN, signed-zero and denormal results may differ from the guest.
	bool relaxed_float = false;
	// Ray queries: recognized traversal loops trace the dispatch's host TLAS.
	bool ray_query = false;
	// Use hardware FP32 flush-to-zero when the device supports it alongside signed-zero/NaN preserve.
	bool denorm_flush_to_zero_f32 = false;
	// Run SPIR-V optimization passes, BDA load vectorization, and read-only buffer decorations.
	bool optimize_spirv = false;
	// Lower Mesh shaders to GLCompute writing vertices/indices to BDA buffers (when VK_EXT_mesh_shader is absent).
	bool mesh_fallback = false;
};

struct MeshFallbackOutputLayout {
	uint32_t vertex_dwords  = 0;
	uint32_t max_vertices   = 0;
	uint32_t max_primitives = 0;
	uint32_t prim_size      = 3;
	uint32_t group_dwords   = 4;
	bool     has_layer      = false;
	bool     has_prim_id    = false;
};

inline constexpr uint32_t MeshFallbackHeaderBinding = 250u;

MeshFallbackOutputLayout ComputeMeshFallbackLayout(const IR::CompiledShaderInfo& info,
                                                   const ShaderMeshInputInfo&    mesh);
std::vector<uint32_t>    BuildMeshFallbackVertexShader(const IR::CompiledShaderInfo&   info,
                                                       const MeshFallbackOutputLayout& layout);

inline constexpr Profile DefaultProfile {};

// Resets and writes backend IDs and descriptor indices; do not emit the same program concurrently.
std::vector<uint32_t> EmitProgram(IR::Program& program, ShaderStageInputInfo input_info,
                                  IR::PushData::Window push_data       = {},
                                  const Profile&       profile         = DefaultProfile,
                                  bool                 emit_debug_info = false);

} // namespace Libs::Graphics::ShaderRecompiler::Spirv

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SPIRVEMITTER_H_ */
