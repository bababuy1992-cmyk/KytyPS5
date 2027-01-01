#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInstructions.h"

namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter {
namespace {

uint32_t MeshArray(EmitterState& state, spv::StorageClass storage, uint32_t type, uint32_t count) {
	const auto array = state.builder.Type(spv::OpTypeArray, type, ConstantU32(state, count));
	return state.builder.DefineGlobalVariable(TypePointer(state, storage, array), storage);
}

uint32_t MeshElement(EmitterState& state, uint32_t variable, spv::StorageClass storage,
                     uint32_t type, uint32_t index) {
	const auto pointer = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain, TypePointer(state, storage, type), pointer,
	                          variable, index);
	return pointer;
}

uint32_t MeshLoad(EmitterState& state, uint32_t variable, spv::StorageClass storage, uint32_t type,
                  uint32_t index) {
	const auto pointer = MeshElement(state, variable, storage, type, index);
	const auto value   = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, type, value, pointer);
	return value;
}

uint32_t MeshOutputType(EmitterState& state, IR::StageOutputKind kind) {
	switch (kind) {
		case IR::StageOutputKind::Layer: return TypeU32(state);
		case IR::StageOutputKind::ClipDistance:
		case IR::StageOutputKind::CullDistance: return TypeF32(state);
		case IR::StageOutputKind::Position:
		case IR::StageOutputKind::Parameter: return TypeF32Vector(state, 4);
		default: EXIT("unsupported mesh output kind=%u\n", static_cast<uint32_t>(kind));
	}
}

uint32_t MeshPrimitiveType(EmitterState& state) {
	const auto size = state.input_info.vertex->mesh.output_primitive_size;
	return size == 1u ? TypeU32(state) : TypeU32Vector(state, size);
}

uint32_t AlignUp4(uint32_t v) { return (v + 3u) & ~3u; }

uint32_t FallbackOutputDwordSize(IR::StageOutputKind kind) {
	switch (kind) {
		case IR::StageOutputKind::Position:
		case IR::StageOutputKind::Parameter: return 4u;
		case IR::StageOutputKind::ClipDistance:
		case IR::StageOutputKind::CullDistance: return 1u;
		default: return 0u;
	}
}

struct FallbackOffsets {
	uint32_t vert_stride_dwords = 0;
	uint32_t prim_stride_dwords = 1;
	uint32_t verts_off_dwords   = 4;
	uint32_t prims_off_dwords   = 4;
	uint32_t group_dwords       = 4;
	bool     has_layer          = false;
	bool     has_prim_id        = false;
};

template <typename Outputs>
FallbackOffsets ComputeFallbackOffsets(const Outputs& outputs, uint32_t max_vertices,
                                       uint32_t max_primitives, bool has_prim_id) {
	FallbackOffsets off {};
	off.has_prim_id = has_prim_id;
	uint32_t v_dwords = 0;
	for (const auto& out: outputs) {
		if (out.kind == IR::StageOutputKind::Layer) {
			off.has_layer = true;
			continue;
		}
		v_dwords += FallbackOutputDwordSize(out.kind);
	}
	off.vert_stride_dwords = AlignUp4(v_dwords);
	off.prim_stride_dwords = 1u + (off.has_layer ? 1u : 0u) + (off.has_prim_id ? 1u : 0u);
	off.verts_off_dwords   = 4u;
	off.prims_off_dwords   = off.verts_off_dwords + max_vertices * off.vert_stride_dwords;
	off.group_dwords =
	    AlignUp4(off.prims_off_dwords + max_primitives * off.prim_stride_dwords);
	return off;
}

uint32_t EmitLoadWorkgroupLinearId(EmitterState& state) {
	const auto wg_var  = InputVariableForKind(state, IR::StageInputKind::WorkgroupId);
	const auto nwg_var = InputVariableForKind(state, IR::StageInputKind::NumWorkgroups);
	const auto wg_vec  = state.builder.AllocateId();
	const auto nwg_vec = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, TypeU32Vector(state, 3), wg_vec, wg_var);
	state.builder.AddFunction(spv::OpLoad, TypeU32Vector(state, 3), nwg_vec, nwg_var);
	const auto wg_x  = state.builder.AllocateId();
	const auto wg_y  = state.builder.AllocateId();
	const auto nwg_x = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), wg_x, wg_vec, 0u);
	state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), wg_y, wg_vec, 1u);
	state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), nwg_x, nwg_vec, 0u);
	const auto row = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpIMul, TypeU32(state), row, wg_y, nwg_x);
	return EmitAddU32(state, row, wg_x);
}

void EmitPhysicalStore(EmitterState& state, uint32_t base_addr, uint64_t byte_offset,
                       uint32_t val_type, uint32_t value) {
	const auto addr = byte_offset == 0
	                      ? base_addr
	                      : Binary(state, spv::OpIAdd, TypeU64(state), base_addr,
	                               ConstantU64(state, byte_offset));
	const auto ptr_type = TypePointer(state, spv::StorageClassPhysicalStorageBuffer, val_type);
	const auto ptr      = Unary(state, spv::OpConvertUToPtr, ptr_type, addr);
	const uint32_t align =
	    ((byte_offset & 15u) == 0u && val_type == TypeF32Vector(state, 4)) ? 16u : 4u;
	state.builder.AddFunction(spv::OpStore, ptr, value, spv::MemoryAccessAlignedMask, align);
}

void EmitWorkgroupBarrier(EmitterState& state) {
	constexpr auto sem = spv::MemorySemanticsAcquireReleaseMask |
	                     spv::MemorySemanticsWorkgroupMemoryMask;
	state.builder.AddFunction(spv::OpControlBarrier, ConstantU32(state, spv::ScopeWorkgroup),
	                          ConstantU32(state, spv::ScopeWorkgroup), ConstantU32(state, sem));
}

void EmitMeshFallbackEntryPoint(EmitterState& state) {
	const auto& mesh = state.input_info.vertex->mesh;
	const auto  off  = ComputeFallbackOffsets(state.outputs, mesh.max_vertices,
	                                          mesh.max_primitives, mesh.output_primitive_id);

	state.builder.AddFunction(spv::OpFunction, TypeVoid(state), state.main_func,
	                          spv::FunctionControlMaskNone, TypeFunction(state));
	EmitLabel(state, state.builder.AllocateId());
	state.builder.AddFunction(spv::OpFunctionCall, TypeVoid(state), state.builder.AllocateId(),
	                          state.mesh_guest_func);
	const auto init_local = EmitLocalInvocationIndex(state);
	const auto is_init_0 = Binary(state, spv::OpIEqual, TypeBool(state), init_local, ConstantU32(state, 0));
	EmitIfCondition(state, is_init_0, [&] {
		state.builder.AddFunction(spv::OpStore, state.mesh_fb_alive_count, ConstantU32(state, 0));
		state.builder.AddFunction(spv::OpStore, state.mesh_fb_global_base, ConstantU32(state, 0));
	});
	EmitBarrier(state);
	EmitWorkgroupBarrier(state);

	const auto raw_verts = MeshLoad(state, state.mesh_allocation, spv::StorageClassWorkgroup,
	                                TypeU32(state), ConstantU32(state, 0));
	const auto raw_prims = MeshLoad(state, state.mesh_allocation, spv::StorageClassWorkgroup,
	                                TypeU32(state), ConstantU32(state, 1));
	const auto vertices =
	    Select(state, TypeU32(state),
	           Binary(state, spv::OpULessThanEqual, TypeBool(state), raw_verts,
	                  ConstantU32(state, mesh.max_vertices)),
	           raw_verts, ConstantU32(state, mesh.max_vertices));
	const auto primitives =
	    Select(state, TypeU32(state),
	           Binary(state, spv::OpULessThanEqual, TypeBool(state), raw_prims,
	                  ConstantU32(state, mesh.max_primitives)),
	           raw_prims, ConstantU32(state, mesh.max_primitives));

	// Load 64-bit output buffer base address (member 0) and indirect header address (member 1).
	const auto hdr_ptr0 = state.builder.AllocateId();
	state.builder.AddFunction(
	    spv::OpAccessChain, TypePointer(state, spv::StorageClassStorageBuffer, TypeU64(state)),
	    hdr_ptr0, state.mesh_fallback_header_var, ConstantU32(state, 0));
	const auto out_addr = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, TypeU64(state), out_addr, hdr_ptr0);
	const auto hdr_ptr1 = state.builder.AllocateId();
	state.builder.AddFunction(
	    spv::OpAccessChain, TypePointer(state, spv::StorageClassStorageBuffer, TypeU64(state)),
	    hdr_ptr1, state.mesh_fallback_header_var, ConstantU32(state, 1));
	const auto indirect_addr = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, TypeU64(state), indirect_addr, hdr_ptr1);

	const auto group_id    = EmitLoadWorkgroupLinearId(state);
	const auto group_id_64 = Unary(state, spv::OpUConvert, TypeU64(state), group_id);
	const auto group_base  = Binary(
	    state, spv::OpIAdd, TypeU64(state), out_addr,
	    Binary(state, spv::OpIMul, TypeU64(state), group_id_64,
	           ConstantU64(state, uint64_t {off.group_dwords} * 4u)));

	const auto local_0 = EmitLocalInvocationIndex(state);
	const auto is_hdr  = Binary(state, spv::OpIEqual, TypeBool(state), local_0, ConstantU32(state, 0));
	EmitIfCondition(state, is_hdr, [&] {
		EmitPhysicalStore(state, group_base, 0u, TypeU32(state), vertices);
		EmitPhysicalStore(state, group_base, 4u, TypeU32(state), primitives);
	});

	for (uint32_t half = 0; half < state.lane_count; half++) {
		state.lane_half      = half;
		const auto index     = EmitLocalInvocationIndex(state);
		const auto is_vertex = Binary(state, spv::OpULessThan, TypeBool(state), index, vertices);
		EmitIfCondition(state, is_vertex, [&] {
			const auto v_base = Binary(
			    state, spv::OpIAdd, TypeU64(state), group_base,
			    Binary(state, spv::OpIAdd, TypeU64(state),
			           ConstantU64(state, uint64_t {off.verts_off_dwords} * 4u),
			           Binary(state, spv::OpIMul, TypeU64(state),
			                  Unary(state, spv::OpUConvert, TypeU64(state), index),
			                  ConstantU64(state, uint64_t {off.vert_stride_dwords} * 4u))));
			uint32_t out_off_bytes = 0;
			for (const auto& output: state.outputs) {
				if (output.kind == IR::StageOutputKind::Layer) continue;
				const auto type = MeshOutputType(state, output.kind);
				const auto val  = MeshLoad(state, output.mesh_data_variable,
				                           spv::StorageClassPrivate, type,
				                           ConstantU32(state, half));
				EmitPhysicalStore(state, v_base, out_off_bytes, type, val);
				out_off_bytes += FallbackOutputDwordSize(output.kind) * 4u;
			}
		});

		const auto is_prim = Binary(state, spv::OpULessThan, TypeBool(state), index, primitives);
		EmitIfCondition(state, is_prim, [&] {
			const auto packed = MeshLoad(state, state.mesh_primitive_data[0],
			                             spv::StorageClassPrivate, TypeU32(state),
			                             ConstantU32(state, half));
			const auto p_base = Binary(
			    state, spv::OpIAdd, TypeU64(state), group_base,
			    Binary(state, spv::OpIAdd, TypeU64(state),
			           ConstantU64(state, uint64_t {off.prims_off_dwords} * 4u),
			           Binary(state, spv::OpIMul, TypeU64(state),
			                  Unary(state, spv::OpUConvert, TypeU64(state), index),
			                  ConstantU64(state, uint64_t {off.prim_stride_dwords} * 4u))));
			EmitPhysicalStore(state, p_base, 0u, TypeU32(state), packed);
			uint32_t p_off = 4u;
			if (off.has_layer) {
				const auto pv_shift = mesh.provoking_vertex * 10u;
				const auto pv_idx   = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpBitFieldUExtract, TypeU32(state), pv_idx, packed,
				                          ConstantU32(state, pv_shift), ConstantU32(state, 9u));
				for (const auto& output: state.outputs) {
					if (output.kind != IR::StageOutputKind::Layer) continue;
					const auto layer = MeshLoad(state, output.mesh_data_variable,
					                            spv::StorageClassWorkgroup, TypeU32(state), pv_idx);
					EmitPhysicalStore(state, p_base, p_off, TypeU32(state), layer);
					p_off += 4u;
					break;
				}
			}
			if (off.has_prim_id) {
				const auto pid = MeshLoad(state, state.mesh_primitive_data[1],
				                          spv::StorageClassPrivate, TypeU32(state),
				                          ConstantU32(state, half));
				EmitPhysicalStore(state, p_base, p_off, TypeU32(state), pid);
			}
			const auto null_bit =
			    EmitBinaryU32(state, spv::OpBitwiseAnd, packed, ConstantU32(state, 0x80000000u));
			const auto alive =
			    Binary(state, spv::OpIEqual, TypeBool(state), null_bit, ConstantU32(state, 0u));
			EmitIfCondition(state, alive, [&] {
				const auto local_slot = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpAtomicIAdd, TypeU32(state), local_slot,
				                          state.mesh_fb_alive_count,
				                          ConstantU32(state, spv::ScopeWorkgroup),
				                          ConstantU32(state, spv::MemorySemanticsMaskNone),
				                          ConstantU32(state, 1u));
				const auto dst = MeshElement(state, state.mesh_fb_alive_prims,
				                             spv::StorageClassWorkgroup, TypeU32(state), local_slot);
				state.builder.AddFunction(spv::OpStore, dst, index);
			});
		});
	}
	// Compact alive primitives: ONE device atomic per non-empty meshlet (zero wasted VS threads!).
	state.lane_half = 0;
	EmitWorkgroupBarrier(state);
	const auto alive_count = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, TypeU32(state), alive_count, state.mesh_fb_alive_count);
	const auto has_alive =
	    Binary(state, spv::OpINotEqual, TypeBool(state), alive_count, ConstantU32(state, 0u));
	const auto claim_cond = Binary(
	    state, spv::OpLogicalAnd, TypeBool(state),
	    Binary(state, spv::OpIEqual, TypeBool(state), EmitLocalInvocationIndex(state),
	           ConstantU32(state, 0u)),
	    has_alive);
	EmitIfCondition(state, claim_cond, [&] {
		const auto add_verts = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpIMul, TypeU32(state), add_verts, alive_count,
		                          ConstantU32(state, mesh.output_primitive_size));
		const auto ind_ptr = Unary(state, spv::OpConvertUToPtr,
		                           TypePointer(state, spv::StorageClassPhysicalStorageBuffer, TypeU32(state)),
		                           indirect_addr);
		const auto base_vtx = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpAtomicIAdd, TypeU32(state), base_vtx, ind_ptr,
		                          ConstantU32(state, spv::ScopeDevice),
		                          ConstantU32(state, spv::MemorySemanticsMaskNone), add_verts);
		state.builder.AddFunction(spv::OpStore, state.mesh_fb_global_base, base_vtx);
	});
	EmitWorkgroupBarrier(state);
	const auto global_vtx_base = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, TypeU32(state), global_vtx_base, state.mesh_fb_global_base);
	const auto global_prim_base = Binary(state, spv::OpUDiv, TypeU32(state), global_vtx_base,
	                                     ConstantU32(state, mesh.output_primitive_size));
	const auto group_shifted = Binary(state, spv::OpShiftLeftLogical, TypeU32(state), group_id,
	                                  ConstantU32(state, 12u));
	for (uint32_t half = 0; half < state.lane_count; half++) {
		state.lane_half = half;
		const auto idx  = EmitLocalInvocationIndex(state);
		const auto cond = Binary(state, spv::OpULessThan, TypeBool(state), idx, alive_count);
		EmitIfCondition(state, cond, [&] {
			const auto pid = MeshLoad(state, state.mesh_fb_alive_prims,
			                          spv::StorageClassWorkgroup, TypeU32(state), idx);
			const auto packed_ref = EmitBinaryU32(state, spv::OpBitwiseOr, group_shifted, pid);
			const auto dst_slot = Unary(state, spv::OpUConvert, TypeU64(state),
			                            EmitAddU32(state, global_prim_base, idx));
			const auto dst_off = Binary(state, spv::OpIAdd, TypeU64(state),
			                            ConstantU64(state, 16u),
			                            Binary(state, spv::OpShiftLeftLogical, TypeU64(state),
			                                   dst_slot, ConstantU32(state, 2u)));
			const auto dst_addr = Binary(state, spv::OpIAdd, TypeU64(state), indirect_addr, dst_off);
			EmitPhysicalStore(state, dst_addr, 0u, TypeU32(state), packed_ref);
		});
	}
	state.lane_half = 0;
	state.builder.AddFunction(spv::OpReturn);
	state.builder.AddFunction(spv::OpFunctionEnd);
}

} // namespace

void DefineMeshOutputs(EmitterState& state, uint32_t clip_distance_count,
                       uint32_t cull_distance_count) {
	const auto& mesh = state.input_info.vertex->mesh;
	if (state.profile.mesh_fallback) {
		for (auto& output: state.outputs) {
			const auto type   = MeshOutputType(state, output.kind);
			const bool shared = output.kind == IR::StageOutputKind::Layer;
			output.mesh_data_variable =
			    MeshArray(state, shared ? spv::StorageClassWorkgroup : spv::StorageClassPrivate,
			              type, shared ? mesh.max_vertices : state.lane_count);
		}
		state.mesh_allocation = MeshArray(state, spv::StorageClassWorkgroup, TypeU32(state), 2);
		state.mesh_fb_alive_count = state.builder.DefineGlobalVariable(
		    TypePointer(state, spv::StorageClassWorkgroup, TypeU32(state)),
		    spv::StorageClassWorkgroup);
		state.mesh_fb_global_base = state.builder.DefineGlobalVariable(
		    TypePointer(state, spv::StorageClassWorkgroup, TypeU32(state)),
		    spv::StorageClassWorkgroup);
		state.mesh_fb_alive_prims = MeshArray(
		    state, spv::StorageClassWorkgroup, TypeU32(state), std::max(mesh.max_primitives, 1u));
		state.mesh_primitive_data[0] =
		    MeshArray(state, spv::StorageClassPrivate, TypeU32(state), state.lane_count);
		if (mesh.output_primitive_id) {
			state.mesh_primitive_data[1] =
			    MeshArray(state, spv::StorageClassPrivate, TypeU32(state), state.lane_count);
		}
		return;
	}
	for (auto& output: state.outputs) {
		const auto type = MeshOutputType(state, output.kind);
		const bool clip = output.kind == IR::StageOutputKind::ClipDistance;
		const bool cull = output.kind == IR::StageOutputKind::CullDistance;
		auto& variable = clip ? state.clip_distance_variable
		                 : cull ? state.cull_distance_variable : output.variable_id;
		if (variable == 0) {
			const auto element_type = clip || cull
			                              ? state.builder.Type(spv::OpTypeArray, type,
			                                                   ConstantU32(state, clip ? clip_distance_count
			                                                                           : cull_distance_count))
			                              : type;
			variable = MeshArray(state, spv::StorageClassOutput, element_type,
			                     output.kind == IR::StageOutputKind::Layer ? mesh.max_primitives
			                                                             : mesh.max_vertices);
			state.interface_variables.push_back(variable);
			state.builder.AddName(variable, output.debug_name.c_str());
			if (output.kind == IR::StageOutputKind::Parameter) {
				state.builder.AddAnnotation(spv::OpDecorate, variable,
				                            spv::DecorationLocation, output.location);
			} else {
				const auto builtin = clip ? spv::BuiltInClipDistance
				                     : cull ? spv::BuiltInCullDistance
				                     : output.kind == IR::StageOutputKind::Layer ? spv::BuiltInLayer
				                                                                 : spv::BuiltInPosition;
				state.builder.AddAnnotation(spv::OpDecorate, variable, spv::DecorationBuiltIn, builtin);
			}
			if (output.kind == IR::StageOutputKind::Layer) {
				state.builder.AddAnnotation(spv::OpDecorate, variable, spv::DecorationPerPrimitiveEXT);
			}
		}
		output.variable_id = variable;
		// Only Layer is read by another invocation, through the primitive's provoking vertex.
		const bool shared = output.kind == IR::StageOutputKind::Layer;
		output.mesh_data_variable =
		    MeshArray(state, shared ? spv::StorageClassWorkgroup : spv::StorageClassPrivate, type,
		              shared ? mesh.max_vertices : state.lane_count);
	}
	state.mesh_allocation = MeshArray(state, spv::StorageClassWorkgroup, TypeU32(state), 2);
	state.mesh_primitive_data[0] =
	    MeshArray(state, spv::StorageClassPrivate, TypeU32(state), state.lane_count);
	state.mesh_primitives = MeshArray(state, spv::StorageClassOutput, MeshPrimitiveType(state),
	                                  mesh.max_primitives);
	const auto per_primitive = [&](uint32_t type, spv::BuiltIn builtin) {
		const auto variable = MeshArray(state, spv::StorageClassOutput, type, mesh.max_primitives);
		state.interface_variables.push_back(variable);
		state.builder.AddAnnotation(spv::OpDecorate, variable, spv::DecorationBuiltIn, builtin);
		state.builder.AddAnnotation(spv::OpDecorate, variable, spv::DecorationPerPrimitiveEXT);
		return variable;
	};
	state.mesh_cull = per_primitive(TypeBool(state), spv::BuiltInCullPrimitiveEXT);
	if (mesh.output_primitive_id) {
		state.mesh_primitive_data[1] =
		    MeshArray(state, spv::StorageClassPrivate, TypeU32(state), state.lane_count);
		state.mesh_primitive_id = per_primitive(TypeI32(state), spv::BuiltInPrimitiveId);
	}
	state.interface_variables.push_back(state.mesh_primitives);
	constexpr spv::BuiltIn indices[] = {spv::BuiltInPrimitivePointIndicesEXT,
	                                    spv::BuiltInPrimitiveLineIndicesEXT,
	                                    spv::BuiltInPrimitiveTriangleIndicesEXT};
	state.builder.AddAnnotation(spv::OpDecorate, state.mesh_primitives, spv::DecorationBuiltIn,
	                            indices[mesh.output_primitive_size - 1u]);
}

uint32_t MeshOutputPointer(EmitterState& state, IR::StageOutputKind kind, uint32_t index) {
	const auto output = std::ranges::find_if(state.outputs, [=](const OutputBinding& binding) {
		return binding.kind == kind && binding.index == index;
	});
	if (output == state.outputs.end()) {
		EXIT("mesh export has no output binding: kind=%u index=%u\n", static_cast<uint32_t>(kind),
		     index);
	}
	const bool shared = kind == IR::StageOutputKind::Layer;
	return MeshElement(
	    state, output->mesh_data_variable,
	    shared ? spv::StorageClassWorkgroup : spv::StorageClassPrivate, MeshOutputType(state, kind),
	    shared ? EmitLocalInvocationIndex(state) : ConstantU32(state, state.lane_half));
}

uint32_t MeshPrimitivePointer(EmitterState& state, uint32_t component) {
	return MeshElement(state, state.mesh_primitive_data[component], spv::StorageClassPrivate, TypeU32(state),
	                   ConstantU32(state, state.lane_half));
}

void EmitMeshAllocate(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state = ctx.state;
	const auto first = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpIEqual, TypeBool(state), first,
	                          EmitLocalInvocationIndex(state), ConstantU32(state, 0));
	EmitIfCondition(state, first, [&] {
		const auto allocation = ctx.Arg(inst, 0);
		for (uint32_t field = 0; field < 2; field++) {
			const auto value = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpBitFieldUExtract, TypeU32(state), value, allocation,
			                          ConstantU32(state, field * 12u),
			                          ConstantU32(state, field == 0 ? 10u : 11u));
			const auto pointer =
			    MeshElement(state, state.mesh_allocation, spv::StorageClassWorkgroup,
			                TypeU32(state), ConstantU32(state, field));
			state.builder.AddFunction(spv::OpStore, pointer, value);
		}
	});
}

void EmitMeshEntryPoint(EmitterState& state) {
	if (state.profile.mesh_fallback) {
		EmitMeshFallbackEntryPoint(state);
		return;
	}
	state.builder.AddFunction(spv::OpFunction, TypeVoid(state), state.main_func,
	                          spv::FunctionControlMaskNone, TypeFunction(state));
	EmitLabel(state, state.builder.AllocateId());
	state.builder.AddFunction(spv::OpFunctionCall, TypeVoid(state), state.builder.AllocateId(),
	                          state.mesh_guest_func);
	// All guest waves finish before the uniform Vulkan allocation and output stores.
	EmitBarrier(state);
	const auto vertices   = MeshLoad(state, state.mesh_allocation, spv::StorageClassWorkgroup,
	                                 TypeU32(state), ConstantU32(state, 0));
	const auto primitives = MeshLoad(state, state.mesh_allocation, spv::StorageClassWorkgroup,
	                                 TypeU32(state), ConstantU32(state, 1));
	state.builder.AddFunction(spv::OpSetMeshOutputsEXT, vertices,
	                          primitives); // OpSetMeshOutputsEXT
	for (uint32_t half = 0; half < state.lane_count; half++) {
		state.lane_half      = half;
		const auto index     = EmitLocalInvocationIndex(state);
		const auto is_vertex = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpULessThan, TypeBool(state), is_vertex, index, vertices);
		EmitIfCondition(state, is_vertex, [&] {
			for (const auto& output: state.outputs) {
				if (output.kind == IR::StageOutputKind::Layer) {
					continue;
				}
				const auto type  = MeshOutputType(state, output.kind);
				const auto value =
				    MeshLoad(state, output.mesh_data_variable, spv::StorageClassPrivate, type,
				             ConstantU32(state, half));
				uint32_t pointer;
				if (output.kind == IR::StageOutputKind::ClipDistance ||
				    output.kind == IR::StageOutputKind::CullDistance) {
					pointer = state.builder.AllocateId();
					state.builder.AddFunction(
					    spv::OpAccessChain, TypePointer(state, spv::StorageClassOutput, type), pointer,
					    output.variable_id, index, ConstantU32(state, output.index));
				} else {
					pointer = MeshElement(state, output.variable_id, spv::StorageClassOutput, type, index);
				}
				state.builder.AddFunction(spv::OpStore, pointer, value);
			}
		});
		const auto is_primitive = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpULessThan, TypeBool(state), is_primitive, index,
		                          primitives);
		EmitIfCondition(state, is_primitive, [&] {
			const auto packed = MeshLoad(state, state.mesh_primitive_data[0], spv::StorageClassPrivate,
			                             TypeU32(state), ConstantU32(state, half));
			const auto size = state.input_info.vertex->mesh.output_primitive_size;
			const auto type = MeshPrimitiveType(state);
			uint32_t   vertex[3] {};
			for (uint32_t component = 0; component < size; component++) {
				vertex[component] = state.builder.AllocateId();
				state.builder.AddFunction(
				    spv::OpBitFieldUExtract, TypeU32(state), vertex[component], packed,
				    ConstantU32(state, component * 10u), ConstantU32(state, 9));
			}
			auto primitive = vertex[0];
			if (size > 1u) {
				primitive = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpCompositeConstruct, type, primitive,
				                          std::span<const uint32_t>(vertex, size));
			}
			state.builder.AddFunction(
			    spv::OpStore,
			    MeshElement(state, state.mesh_primitives, spv::StorageClassOutput, type, index),
			    primitive);
			if (state.mesh_primitive_id) {
				const auto payload = MeshLoad(state, state.mesh_primitive_data[1], spv::StorageClassPrivate,
				                              TypeU32(state), ConstantU32(state, half));
				const auto id = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpBitcast, TypeI32(state), id, payload);
				state.builder.AddFunction(spv::OpStore,
				                          MeshElement(state, state.mesh_primitive_id, spv::StorageClassOutput,
				                                      TypeI32(state), index), id);
			}
			const auto null_bit =
			    EmitBinaryU32(state, spv::OpBitwiseAnd, packed, ConstantU32(state, 0x80000000u));
			const auto culled = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpINotEqual, TypeBool(state), culled, null_bit,
			                          ConstantU32(state, 0));
			state.builder.AddFunction(spv::OpStore,
			                          MeshElement(state, state.mesh_cull, spv::StorageClassOutput,
			                                      TypeBool(state), index),
			                          culled);
			for (const auto& output: state.outputs) {
				if (output.kind != IR::StageOutputKind::Layer) {
					continue;
				}
				const auto layer = MeshLoad(state, output.mesh_data_variable,
				                            spv::StorageClassWorkgroup, TypeU32(state),
				                            vertex[state.input_info.vertex->mesh.provoking_vertex]);
				const auto pointer = MeshElement(state, output.variable_id, spv::StorageClassOutput,
				                                 TypeU32(state), index);
				state.builder.AddFunction(spv::OpStore, pointer, layer);
			}
		});
	}
	state.lane_half = 0;
	state.builder.AddFunction(spv::OpReturn);
	state.builder.AddFunction(spv::OpFunctionEnd);
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter

namespace Libs::Graphics::ShaderRecompiler::Spirv {

MeshFallbackOutputLayout ComputeMeshFallbackLayout(const IR::CompiledShaderInfo& info,
                                                   const ShaderMeshInputInfo&    mesh) {
	const auto off = Emitter::ComputeFallbackOffsets(info.info.outputs, mesh.max_vertices,
	                                                 mesh.max_primitives, mesh.output_primitive_id);
	return {.vertex_dwords  = off.vert_stride_dwords,
	        .max_vertices   = mesh.max_vertices,
	        .max_primitives = mesh.max_primitives,
	        .prim_size      = mesh.output_primitive_size,
	        .group_dwords   = off.group_dwords,
	        .has_layer      = off.has_layer,
	        .has_prim_id    = off.has_prim_id};
}

std::vector<uint32_t> BuildMeshFallbackVertexShader(const IR::CompiledShaderInfo&   info,
                                                    const MeshFallbackOutputLayout& layout) {
	Builder b(0x00010300u);
	b.RequireCapability(spv::CapabilityShader);
	b.RequireCapability(spv::CapabilityInt64);
	b.RequireCapability(spv::CapabilityPhysicalStorageBufferAddresses);
	b.RequireExtension("SPV_KHR_physical_storage_buffer");
	b.AddMemoryModel(spv::AddressingModelPhysicalStorageBuffer64, spv::MemoryModelGLSL450);

	const auto t_void = b.Type(spv::OpTypeVoid);
	const auto t_bool = b.Type(spv::OpTypeBool);
	const auto t_u32  = b.Type(spv::OpTypeInt, 32u, 0u);
	const auto t_i32  = b.Type(spv::OpTypeInt, 32u, 1u);
	const auto t_u64  = b.Type(spv::OpTypeInt, 64u, 0u);
	const auto t_f32  = b.Type(spv::OpTypeFloat, 32u);
	const auto t_vec4 = b.Type(spv::OpTypeVector, t_f32, 4u);
	const auto t_fn   = b.Type(spv::OpTypeFunction, t_void);

	const auto c_u32 = [&](uint32_t v) { return b.Constant(spv::OpConstant, t_u32, v); };
	const auto c_u64 = [&](uint64_t v) {
		return b.Constant(spv::OpConstant, t_u64, static_cast<uint32_t>(v),
		                  static_cast<uint32_t>(v >> 32u));
	};
	const auto c_f2  = b.Constant(spv::OpConstant, t_f32, 0x40000000u);
	const auto c_f1  = b.Constant(spv::OpConstant, t_f32, 0x3f800000u);
	const auto c_v40 = b.Constant(spv::OpConstantComposite, t_vec4, c_f2, c_f2, c_f2, c_f1);

	const auto p_in_i32   = b.Type(spv::OpTypePointer, spv::StorageClassInput, t_i32);
	const auto p_out_vec4 = b.Type(spv::OpTypePointer, spv::StorageClassOutput, t_vec4);
	const auto p_out_f32  = b.Type(spv::OpTypePointer, spv::StorageClassOutput, t_f32);
	const auto p_out_i32  = b.Type(spv::OpTypePointer, spv::StorageClassOutput, t_i32);
	const auto p_phys_u32 = b.Type(spv::OpTypePointer, spv::StorageClassPhysicalStorageBuffer, t_u32);
	const auto p_phys_f32 = b.Type(spv::OpTypePointer, spv::StorageClassPhysicalStorageBuffer, t_f32);
	const auto p_phys_v4  = b.Type(spv::OpTypePointer, spv::StorageClassPhysicalStorageBuffer, t_vec4);

	std::vector<uint32_t> interfaces;
	const auto v_vid = b.DefineGlobalVariable(p_in_i32, spv::StorageClassInput);
	const auto v_iid = b.DefineGlobalVariable(p_in_i32, spv::StorageClassInput);
	b.AddAnnotation(spv::OpDecorate, v_vid, spv::DecorationBuiltIn, spv::BuiltInVertexIndex);
	b.AddAnnotation(spv::OpDecorate, v_iid, spv::DecorationBuiltIn, spv::BuiltInInstanceIndex);
	interfaces.push_back(v_vid);
	interfaces.push_back(v_iid);

	// Header descriptor binding 250 (set 0)
	const auto t_hdr = b.DecoratedType(
	    spv::OpTypeStruct,
	    {{spv::OpMemberDecorate, {0, spv::DecorationOffset, 0}},
	     {spv::OpMemberDecorate, {1, spv::DecorationOffset, 8}},
	     {spv::OpDecorate, {spv::DecorationBlock}}},
	    t_u64, t_u64);
	const auto p_ssbo_hdr = b.Type(spv::OpTypePointer, spv::StorageClassStorageBuffer, t_hdr);
	const auto p_ssbo_u64 = b.Type(spv::OpTypePointer, spv::StorageClassStorageBuffer, t_u64);
	const auto v_hdr      = b.DefineGlobalVariable(p_ssbo_hdr, spv::StorageClassStorageBuffer);
	b.AddAnnotation(spv::OpDecorate, v_hdr, spv::DecorationDescriptorSet, 0u);
	b.AddAnnotation(spv::OpDecorate, v_hdr, spv::DecorationBinding, MeshFallbackHeaderBinding);
	b.AddAnnotation(spv::OpDecorate, v_hdr, spv::DecorationNonWritable);

	const auto v_pos = b.DefineGlobalVariable(p_out_vec4, spv::StorageClassOutput);
	b.AddAnnotation(spv::OpDecorate, v_pos, spv::DecorationBuiltIn, spv::BuiltInPosition);
	interfaces.push_back(v_pos);

	uint32_t clip_count = 0, cull_count = 0;
	for (const auto& o: info.info.outputs) {
		if (o.kind == IR::StageOutputKind::ClipDistance) clip_count = std::max(clip_count, o.index + 1u);
		if (o.kind == IR::StageOutputKind::CullDistance) cull_count = std::max(cull_count, o.index + 1u);
	}
	uint32_t v_clip = 0, v_cull = 0, v_layer = 0;
	if (clip_count != 0) {
		b.RequireCapability(spv::CapabilityClipDistance);
		const auto t_arr = b.Type(spv::OpTypeArray, t_f32, c_u32(clip_count));
		v_clip = b.DefineGlobalVariable(b.Type(spv::OpTypePointer, spv::StorageClassOutput, t_arr),
		                                spv::StorageClassOutput);
		b.AddAnnotation(spv::OpDecorate, v_clip, spv::DecorationBuiltIn, spv::BuiltInClipDistance);
		interfaces.push_back(v_clip);
	}
	if (cull_count != 0) {
		b.RequireCapability(spv::CapabilityCullDistance);
		const auto t_arr = b.Type(spv::OpTypeArray, t_f32, c_u32(cull_count));
		v_cull = b.DefineGlobalVariable(b.Type(spv::OpTypePointer, spv::StorageClassOutput, t_arr),
		                                spv::StorageClassOutput);
		b.AddAnnotation(spv::OpDecorate, v_cull, spv::DecorationBuiltIn, spv::BuiltInCullDistance);
		interfaces.push_back(v_cull);
	}
	if (layout.has_layer) {
		b.RequireVersion(0x00010500u);
		b.RequireCapability(spv::CapabilityShaderLayer);
		v_layer = b.DefineGlobalVariable(p_out_i32, spv::StorageClassOutput);
		b.AddAnnotation(spv::OpDecorate, v_layer, spv::DecorationBuiltIn, spv::BuiltInLayer);
		interfaces.push_back(v_layer);
	}

	const auto off = Emitter::ComputeFallbackOffsets(info.info.outputs, layout.max_vertices,
	                                                 layout.max_primitives, layout.has_prim_id);
	struct OutVar {
		IR::StageOutputKind kind;
		uint32_t            index;
		uint32_t            var_id;
		uint32_t            offset_bytes;
	};
	std::vector<OutVar> out_vars;
	uint32_t cur_off = 0;
	for (const auto& o: info.info.outputs) {
		if (o.kind == IR::StageOutputKind::Layer) continue;
		uint32_t var = 0;
		if (o.kind == IR::StageOutputKind::Position) {
			var = v_pos;
		} else if (o.kind == IR::StageOutputKind::ClipDistance) {
			var = v_clip;
		} else if (o.kind == IR::StageOutputKind::CullDistance) {
			var = v_cull;
		} else if (o.kind == IR::StageOutputKind::Parameter) {
			var = b.DefineGlobalVariable(p_out_vec4, spv::StorageClassOutput);
			b.AddAnnotation(spv::OpDecorate, var, spv::DecorationLocation, o.location);
			interfaces.push_back(var);
		}
		out_vars.push_back({o.kind, o.index, var, cur_off});
		cur_off += Emitter::FallbackOutputDwordSize(o.kind) * 4u;
	}

	const auto fn = b.AllocateId();
	b.AddFunction(spv::OpFunction, t_void, fn, spv::FunctionControlMaskNone, t_fn);
	const auto l_entry = b.AllocateId();
	b.AddFunction(spv::OpLabel, l_entry);

	// Degenerate default: discarded by rasterizer if prim is out of range or culled.
	b.AddFunction(spv::OpStore, v_pos, c_v40);

	const auto vid_i = b.AllocateId(); b.AddFunction(spv::OpLoad, t_i32, vid_i, v_vid);
	const auto vid_u = b.AllocateId(); b.AddFunction(spv::OpBitcast, t_u32, vid_u, vid_i);
	const auto alive_slot = b.AllocateId();
	const auto corner     = b.AllocateId();
	b.AddFunction(spv::OpUDiv, t_u32, alive_slot, vid_u, c_u32(layout.prim_size));
	b.AddFunction(spv::OpUMod, t_u32, corner, vid_u, c_u32(layout.prim_size));

	const auto p_hdr0 = b.AllocateId();
	b.AddFunction(spv::OpAccessChain, p_ssbo_u64, p_hdr0, v_hdr, c_u32(0));
	const auto out_addr = b.AllocateId();
	b.AddFunction(spv::OpLoad, t_u64, out_addr, p_hdr0);
	const auto p_hdr1 = b.AllocateId();
	b.AddFunction(spv::OpAccessChain, p_ssbo_u64, p_hdr1, v_hdr, c_u32(1));
	const auto indirect_addr = b.AllocateId();
	b.AddFunction(spv::OpLoad, t_u64, indirect_addr, p_hdr1);

	auto load_u32 = [&](uint32_t addr) {
		const auto p = b.AllocateId(); b.AddFunction(spv::OpConvertUToPtr, p_phys_u32, p, addr);
		const auto v = b.AllocateId();
		b.AddFunction(spv::OpLoad, t_u32, v, p, spv::MemoryAccessAlignedMask, uint32_t {4});
		return v;
	};
	// Read compacted (group_id << 12) | prim_id entry — every vertex launched here is guaranteed alive!
	const auto as_64   = b.AllocateId(); b.AddFunction(spv::OpUConvert, t_u64, as_64, alive_slot);
	const auto ref_off = b.AllocateId(); b.AddFunction(spv::OpShiftLeftLogical, t_u64, ref_off, as_64, c_u32(2u));
	const auto ref_o2  = b.AllocateId(); b.AddFunction(spv::OpIAdd, t_u64, ref_o2, ref_off, c_u64(16u));
	const auto ref_ptr = b.AllocateId(); b.AddFunction(spv::OpIAdd, t_u64, ref_ptr, indirect_addr, ref_o2);
	const auto packed_ref = load_u32(ref_ptr);
	const auto group_id   = b.AllocateId();
	const auto prim_id    = b.AllocateId();
	b.AddFunction(spv::OpShiftRightLogical, t_u32, group_id, packed_ref, c_u32(12u));
	b.AddFunction(spv::OpBitwiseAnd, t_u32, prim_id, packed_ref, c_u32(0xfffu));

	const auto gid_64 = b.AllocateId(); b.AddFunction(spv::OpUConvert, t_u64, gid_64, group_id);
	const auto g_off  = b.AllocateId();
	b.AddFunction(spv::OpIMul, t_u64, g_off, gid_64, c_u64(uint64_t {off.group_dwords} * 4u));
	const auto g_base = b.AllocateId();
	b.AddFunction(spv::OpIAdd, t_u64, g_base, out_addr, g_off);

	const auto actual_verts = load_u32(g_base);
	const auto pid_64 = b.AllocateId(); b.AddFunction(spv::OpUConvert, t_u64, pid_64, prim_id);
	const auto p_rel  = b.AllocateId();
	b.AddFunction(spv::OpIMul, t_u64, p_rel, pid_64, c_u64(uint64_t {off.prim_stride_dwords} * 4u));
	const auto p_rel2 = b.AllocateId();
	b.AddFunction(spv::OpIAdd, t_u64, p_rel2, p_rel, c_u64(uint64_t {off.prims_off_dwords} * 4u));
	const auto p_addr = b.AllocateId(); b.AddFunction(spv::OpIAdd, t_u64, p_addr, g_base, p_rel2);
	const auto packed = load_u32(p_addr);

	const auto shift = b.AllocateId();
	b.AddFunction(spv::OpIMul, t_u32, shift, corner, c_u32(10u));
	const auto v_idx = b.AllocateId();
	b.AddFunction(spv::OpBitFieldUExtract, t_u32, v_idx, packed, shift, c_u32(9u));
	const auto v_ok  = b.AllocateId();
	b.AddFunction(spv::OpULessThan, t_bool, v_ok, v_idx, actual_verts);
	const auto l_emit = b.AllocateId(), l_end = b.AllocateId();
	b.AddFunction(spv::OpSelectionMerge, l_end, spv::SelectionControlMaskNone);
	b.AddFunction(spv::OpBranchConditional, v_ok, l_emit, l_end);

	b.AddFunction(spv::OpLabel, l_emit);
	const auto vi_64 = b.AllocateId(); b.AddFunction(spv::OpUConvert, t_u64, vi_64, v_idx);
	const auto v_rel = b.AllocateId();
	b.AddFunction(spv::OpIMul, t_u64, v_rel, vi_64, c_u64(uint64_t {off.vert_stride_dwords} * 4u));
	const auto v_rel2 = b.AllocateId();
	b.AddFunction(spv::OpIAdd, t_u64, v_rel2, v_rel, c_u64(uint64_t {off.verts_off_dwords} * 4u));
	const auto v_base = b.AllocateId(); b.AddFunction(spv::OpIAdd, t_u64, v_base, g_base, v_rel2);

	for (const auto& ov: out_vars) {
		const auto addr = ov.offset_bytes == 0 ? v_base : b.AllocateId();
		if (ov.offset_bytes != 0) {
			b.AddFunction(spv::OpIAdd, t_u64, addr, v_base, c_u64(ov.offset_bytes));
		}
		if (ov.kind == IR::StageOutputKind::Position || ov.kind == IR::StageOutputKind::Parameter) {
			const auto p = b.AllocateId(); b.AddFunction(spv::OpConvertUToPtr, p_phys_v4, p, addr);
			const auto v = b.AllocateId();
			const uint32_t align = (ov.offset_bytes & 15u) == 0u ? 16u : 4u;
			b.AddFunction(spv::OpLoad, t_vec4, v, p, spv::MemoryAccessAlignedMask, align);
			b.AddFunction(spv::OpStore, ov.var_id, v);
		} else {
			const auto p = b.AllocateId(); b.AddFunction(spv::OpConvertUToPtr, p_phys_f32, p, addr);
			const auto v = b.AllocateId();
			b.AddFunction(spv::OpLoad, t_f32, v, p, spv::MemoryAccessAlignedMask, uint32_t {4});
			const auto dst_p = b.AllocateId();
			b.AddFunction(spv::OpAccessChain, p_out_f32, dst_p, ov.var_id, c_u32(ov.index));
			b.AddFunction(spv::OpStore, dst_p, v);
		}
	}
	if (layout.has_layer && v_layer != 0) {
		const auto l_addr = b.AllocateId(); b.AddFunction(spv::OpIAdd, t_u64, l_addr, p_addr, c_u64(4u));
		const auto l_u32  = load_u32(l_addr);
		const auto l_i32  = b.AllocateId(); b.AddFunction(spv::OpBitcast, t_i32, l_i32, l_u32);
		b.AddFunction(spv::OpStore, v_layer, l_i32);
	}
	b.AddFunction(spv::OpBranch, l_end);

	b.AddFunction(spv::OpLabel, l_end);
	b.AddFunction(spv::OpReturn);
	b.AddFunction(spv::OpFunctionEnd);

	b.AddEntryPoint(spv::ExecutionModelVertex, fn, "main", interfaces);
	return b.Build();
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv
