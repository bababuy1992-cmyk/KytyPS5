#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInstructions.h"

#include "common/assert.h"

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <functional>
#include <optional>
#include <type_traits>
#include <unordered_set>
#include <utility>

namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter {
namespace {

void EmitKillIfBoolFalse(EmitterState& state, uint32_t active) {
	const auto kill_label  = state.builder.AllocateId();
	const auto merge_label = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpSelectionMerge, merge_label, spv::SelectionControlMaskNone);
	state.builder.AddFunction(spv::OpBranchConditional, active, merge_label, kill_label);
	EmitLabel(state, kill_label);
	state.builder.AddFunction(spv::OpKill);
	EmitLabel(state, merge_label);
}

void EmitKillIfPixelValidMaskInactive(EmitterState& state) {
	if (state.pixel_valid_mask_variable == 0) {
		return;
	}

	const auto mask_value = state.builder.AllocateId();
	const auto active     = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, TypeU32(state), mask_value,
	                          state.pixel_valid_mask_variable);
	state.builder.AddFunction(spv::OpINotEqual, TypeBool(state), active, mask_value,
	                          ConstantU32(state, 0));
	EmitKillIfBoolFalse(state, active);
}

uint32_t SpillPointerType(ValueEmitContext& ctx, IR::Type type) {
	const auto value_type = TypeId(ctx.state, type);
	return value_type == 0 ? 0 : TypePointer(ctx.state, spv::StorageClassFunction, value_type);
}

struct DeferredPhiPatch {
	DeferredPhi     phi;
	const IR::Inst* instruction = nullptr;
	uint32_t        half        = 0;
};

struct StructuredFunctionState {
	std::unordered_map<const IR::Block*, uint32_t> block_exit_labels;
	std::vector<DeferredPhiPatch>                  deferred_phis;
};

struct DispatcherFunctionState {
	std::array<std::unordered_map<const IR::Inst*, uint32_t>, 2> spills;
	uint32_t                                      header_label       = 0;
	uint32_t                                      select_label       = 0;
	uint32_t                                      after_switch_label = 0;
	uint32_t                                      continue_label     = 0;
	uint32_t                                      merge_label        = 0;
};

void StoreDispatcherPhiEdge(ValueEmitContext& ctx, const DispatcherFunctionState& dispatcher,
                            const IR::Block* from, const IR::Block* to) {
	if (to == nullptr) {
		return;
	}
	for (const auto& phi: *to) {
		if (phi.GetOpcode() != IR::ValueOpcode::Phi) {
			break;
		}
		for (size_t index = 0; index < phi.NumArgs(); index++) {
			if (phi.PhiBlock(index) == from) {
				ctx.state.builder.AddFunction(spv::OpStore, dispatcher.spills[ctx.half].at(&phi),
				                              ctx.Def(phi.Arg(index)));
				break;
			}
		}
	}
}

void EmitReturn(ValueEmitContext& ctx) {
	EmitKillIfPixelValidMaskInactive(ctx.state);
	if (ctx.state.object_primitive_id_variable != 0) {
		auto& state = ctx.state;
		const auto primitive = EmitGetBuiltin(
		    ctx, IR::Value {static_cast<uint32_t>(IR::StageInputKind::PrimitiveId)}, IR::Value {0u});
		const auto object = EmitPushDataLoad(state, ConstantU32(state, IR::PushData::ObjectIdDword));
		state.builder.AddFunction(spv::OpStore, state.object_primitive_id_variable,
		                          EmitAddU32(state, object, primitive));
	}
	ctx.state.builder.AddFunction(spv::OpReturn);
}

void EmitStructuredTerminator(ValueEmitContext& ctx, const IR::Block* block) {
	const auto& term       = block->terminator;
	const auto  emit_merge = [&]() {
		if (term.loop_header) {
			const auto* merge = term.merge_block;
			const auto* cont  = term.continue_block;
			if (merge != nullptr && cont != nullptr) {
				ctx.state.builder.AddFunction(spv::OpLoopMerge, merge->Definition(),
				                              cont->Definition(), spv::LoopControlMaskNone);
			}
		} else if (term.kind == CFG::TerminatorKind::ConditionalBranch &&
		           term.merge_block != nullptr) {
			ctx.state.builder.AddFunction(spv::OpSelectionMerge, term.merge_block->Definition(),
			                              spv::SelectionControlMaskNone);
		}
	};

	switch (term.kind) {
		case CFG::TerminatorKind::Branch: {
			const auto* target = term.true_block;
			if (target == nullptr) {
				EmitReturn(ctx);
				return;
			}
			emit_merge();
			ctx.state.builder.AddFunction(spv::OpBranch, target->Definition());
			return;
		}
		case CFG::TerminatorKind::ConditionalBranch: {
			const auto* true_block  = term.true_block;
			const auto* false_block = term.false_block;
			if (true_block == nullptr || false_block == nullptr) {
				EmitReturn(ctx);
				return;
			}
			const auto condition = ctx.Def(block->Condition());
			emit_merge();
			ctx.state.builder.AddFunction(spv::OpBranchConditional, condition,
			                              true_block->Definition(), false_block->Definition());
			return;
		}
		default: EmitReturn(ctx); return;
	}
}

void EmitDispatcherTarget(ValueEmitContext& ctx, const DispatcherFunctionState& dispatcher,
                          const IR::Block* from, const IR::Block* block) {
	if (block != nullptr) {
		StoreDispatcherPhiEdge(ctx, dispatcher, from, block);
		if (ctx.other_half != nullptr) {
			StoreDispatcherPhiEdge(*ctx.other_half, dispatcher, from, block);
		}
	}
}

uint32_t EmitDispatcherNextPc(ValueEmitContext& ctx, const DispatcherFunctionState& dispatcher,
                              const IR::Block* block) {
	const auto& term = block->terminator;
	switch (term.kind) {
		case CFG::TerminatorKind::Branch:
			EmitDispatcherTarget(ctx, dispatcher, block, term.true_block);
			return ConstantU32(ctx.state, term.true_block->id);
		case CFG::TerminatorKind::ConditionalBranch: {
			EmitDispatcherTarget(ctx, dispatcher, block, term.true_block);
			EmitDispatcherTarget(ctx, dispatcher, block, term.false_block);
			const auto selected = ctx.state.builder.AllocateId();
			ctx.state.builder.AddFunction(spv::OpSelect, TypeU32(ctx.state), selected,
			                              ctx.Def(block->Condition()),
			                              ConstantU32(ctx.state, term.true_block->id),
			                              ConstantU32(ctx.state, term.false_block->id));
			return selected;
		}
		case CFG::TerminatorKind::IndirectBranch: {
			for (const auto* target: block->ImmSuccessors()) {
				EmitDispatcherTarget(ctx, dispatcher, block, target);
			}
			uint32_t selected = ConstantU32(ctx.state, UINT32_MAX);
			const auto selector = ctx.Def(block->IndirectTarget());
			for (const auto& branch: term.cases) {
				const auto match = ctx.state.builder.AllocateId();
				const auto next  = ctx.state.builder.AllocateId();
				ctx.state.builder.AddFunction(spv::OpIEqual, TypeBool(ctx.state), match, selector,
				                              ConstantU32(ctx.state, branch.value));
				ctx.state.builder.AddFunction(spv::OpSelect, TypeU32(ctx.state), next, match,
				                              ConstantU32(ctx.state, branch.target->id), selected);
				selected = next;
			}
			return selected;
		}
		default: return ConstantU32(ctx.state, UINT32_MAX);
	}
}

template <typename T>
decltype(auto) Arg(ValueEmitContext& ctx, const IR::Inst& inst, size_t index) {
	if constexpr (std::is_same_v<T, const IR::Inst&>) {
		return inst;
	} else if constexpr (std::is_same_v<T, IR::Value>) {
		return inst.Arg(index);
	} else if constexpr (std::is_same_v<T, IR::ScalarReg>) {
		return inst.Arg(index).ScalarRegister();
	} else {
		static_assert(std::is_same_v<T, uint32_t>);
		return ctx.Def(inst.Arg(index));
	}
}

template <typename Context, typename Return, typename... Args>
void Invoke(Return (*emit)(Context&, Args...), ValueEmitContext& ctx, const IR::Inst& inst) {
	// A full instruction keeps metadata and predicated/lane operand loads lazy.
	static_assert(std::is_same_v<Context, ValueEmitContext> ||
	              std::is_same_v<Context, EmitterState>);
	auto& context = [&]() -> Context& {
		if constexpr (std::is_same_v<Context, EmitterState>)
			return ctx.state;
		else
			return ctx;
	}();
	constexpr bool has_inst = (std::is_same_v<Args, const IR::Inst&> || ...);
	[&]<size_t... I>(std::index_sequence<I...>) {
		static_assert(((!std::is_same_v<Args, const IR::Inst&> || I == 0) && ...));
		const auto call = [&] {
			return emit(context, Arg<Args>(ctx, inst, I - (has_inst && I != 0))...);
		};
		if constexpr (std::is_void_v<Return>) {
			call();
		} else {
			static_assert(std::is_same_v<Return, uint32_t>);
			ctx.Define(inst, call());
		}
	}(std::index_sequence_for<Args...> {});
}

bool IsAlwaysUniformAcrossHalves(IR::ValueOpcode op) {
	switch (op) {
		case IR::ValueOpcode::Ballot:
		case IR::ValueOpcode::ReadFirstLane:
		case IR::ValueOpcode::SubgroupReduceU32:
		case IR::ValueOpcode::ReadConstBuffer:
		case IR::ValueOpcode::ReadRealtimeClock:
		case IR::ValueOpcode::GetUserData:
		case IR::ValueOpcode::GetDispatchThreadExtent:
		case IR::ValueOpcode::GetShaderBase:
		case IR::ValueOpcode::ReadConst: return true;
		default: return false;
	}
}

bool IsUniformValueOp(IR::ValueOpcode op) {
	switch (op) {
		case IR::ValueOpcode::BitCastU16F16:
		case IR::ValueOpcode::BitCastF16U16:
		case IR::ValueOpcode::BitCastU32F32:
		case IR::ValueOpcode::BitCastF32U32:
		case IR::ValueOpcode::BitCastU64F64:
		case IR::ValueOpcode::BitCastF64U64:
		case IR::ValueOpcode::ConvertU16U32:
		case IR::ValueOpcode::ConvertU32U16:
		case IR::ValueOpcode::ConvertU8U32:
		case IR::ValueOpcode::ConvertU32U8:
		case IR::ValueOpcode::CompositeConstructU64:
		case IR::ValueOpcode::CompositeConstructU32x2:
		case IR::ValueOpcode::CompositeConstructU32x3:
		case IR::ValueOpcode::CompositeConstructF32x2:
		case IR::ValueOpcode::CompositeConstructU32x4:
		case IR::ValueOpcode::CompositeExtractU64:
		case IR::ValueOpcode::CompositeExtractU32x2:
		case IR::ValueOpcode::CompositeExtractU32x3:
		case IR::ValueOpcode::CompositeExtractU32x4:
		case IR::ValueOpcode::BitFieldInsert:
		case IR::ValueOpcode::BitFieldUExtract:
		case IR::ValueOpcode::BitFieldSExtract:
		case IR::ValueOpcode::SelectU1:
		case IR::ValueOpcode::SelectU32:
		case IR::ValueOpcode::SelectF32:
		case IR::ValueOpcode::SelectF64:
		case IR::ValueOpcode::IAdd32:
		case IR::ValueOpcode::IAdd64:
		case IR::ValueOpcode::ISub32:
		case IR::ValueOpcode::ISub64:
		case IR::ValueOpcode::IMul32:
		case IR::ValueOpcode::UDiv32:
		case IR::ValueOpcode::SMulHi:
		case IR::ValueOpcode::UMulHi:
		case IR::ValueOpcode::IAbs32:
		case IR::ValueOpcode::ShiftLeftLogical32:
		case IR::ValueOpcode::ShiftLeftLogical64:
		case IR::ValueOpcode::ShiftRightLogical32:
		case IR::ValueOpcode::ShiftRightLogical64:
		case IR::ValueOpcode::ShiftRightArithmetic32:
		case IR::ValueOpcode::ShiftRightArithmetic64:
		case IR::ValueOpcode::BitwiseAnd32:
		case IR::ValueOpcode::BitwiseAnd64:
		case IR::ValueOpcode::BitwiseOr32:
		case IR::ValueOpcode::BitwiseXor32:
		case IR::ValueOpcode::BitwiseNot32:
		case IR::ValueOpcode::BitReverse32:
		case IR::ValueOpcode::BitCount32:
		case IR::ValueOpcode::FindUMsb32:
		case IR::ValueOpcode::FindILsb32:
		case IR::ValueOpcode::SMin32:
		case IR::ValueOpcode::UMin32:
		case IR::ValueOpcode::SMax32:
		case IR::ValueOpcode::UMax32:
		case IR::ValueOpcode::SLessThan32:
		case IR::ValueOpcode::ULessThan32:
		case IR::ValueOpcode::IEqual32:
		case IR::ValueOpcode::INotEqual32:
		case IR::ValueOpcode::SLessThanEqual32:
		case IR::ValueOpcode::ULessThanEqual32:
		case IR::ValueOpcode::SGreaterThan32:
		case IR::ValueOpcode::UGreaterThan32:
		case IR::ValueOpcode::SGreaterThanEqual32:
		case IR::ValueOpcode::UGreaterThanEqual32:
		case IR::ValueOpcode::LogicalOr:
		case IR::ValueOpcode::LogicalAnd:
		case IR::ValueOpcode::LogicalXor:
		case IR::ValueOpcode::LogicalNot:
		case IR::ValueOpcode::GetBufferResourceIndex:
		case IR::ValueOpcode::ConvertF32F16:
		case IR::ValueOpcode::ConvertF16F32:
		case IR::ValueOpcode::ConvertS32F32:
		case IR::ValueOpcode::ConvertU32F32:
		case IR::ValueOpcode::ConvertF32S32:
		case IR::ValueOpcode::ConvertF64S32:
		case IR::ValueOpcode::ConvertF32F64:
		case IR::ValueOpcode::ConvertF64F32:
		case IR::ValueOpcode::ConvertF32U32:
		case IR::ValueOpcode::ConvertF64U32:
		case IR::ValueOpcode::PackHalf2x16:
		case IR::ValueOpcode::PackSnorm2x16:
		case IR::ValueOpcode::PackUnorm2x16:
		case IR::ValueOpcode::PackFloat2x16Rtz:
		case IR::ValueOpcode::FPAbs32:
		case IR::ValueOpcode::FPNeg32:
		case IR::ValueOpcode::FPSaturate32:
		case IR::ValueOpcode::FPAdd32:
		case IR::ValueOpcode::FPSub32:
		case IR::ValueOpcode::FPMul32:
		case IR::ValueOpcode::FPFma32:
		case IR::ValueOpcode::FPMad32:
		case IR::ValueOpcode::FPMin32:
		case IR::ValueOpcode::FPMax32:
		case IR::ValueOpcode::FPMinTri32:
		case IR::ValueOpcode::FPMaxTri32:
		case IR::ValueOpcode::FPMedTri32:
		case IR::ValueOpcode::FPAdd64:
		case IR::ValueOpcode::FPMul64:
		case IR::ValueOpcode::FPFma64:
		case IR::ValueOpcode::FPRecip64:
		case IR::ValueOpcode::FPMin64:
		case IR::ValueOpcode::FPMax64:
		case IR::ValueOpcode::FPRecip32:
		case IR::ValueOpcode::FPRecipIFlag32:
		case IR::ValueOpcode::FPRecipSqrt32:
		case IR::ValueOpcode::FPSqrt:
		case IR::ValueOpcode::FPSin:
		case IR::ValueOpcode::FPCos:
		case IR::ValueOpcode::FPExp2:
		case IR::ValueOpcode::FPLog2:
		case IR::ValueOpcode::FPLdexp:
		case IR::ValueOpcode::FPRoundEven32:
		case IR::ValueOpcode::FPFloor32:
		case IR::ValueOpcode::FPCeil32:
		case IR::ValueOpcode::FPTrunc32:
		case IR::ValueOpcode::FPFloor64:
		case IR::ValueOpcode::FPCeil64:
		case IR::ValueOpcode::FPTrunc64:
		case IR::ValueOpcode::FPFract32:
		case IR::ValueOpcode::FPFract64:
		case IR::ValueOpcode::SMinTri32:
		case IR::ValueOpcode::UMinTri32:
		case IR::ValueOpcode::SMaxTri32:
		case IR::ValueOpcode::UMaxTri32:
		case IR::ValueOpcode::SMedTri32:
		case IR::ValueOpcode::UMedTri32:
		case IR::ValueOpcode::SLessThan64:
		case IR::ValueOpcode::SLessThanEqual64:
		case IR::ValueOpcode::ULessThanEqual64:
		case IR::ValueOpcode::UGreaterThanEqual64:
		case IR::ValueOpcode::ULessThan64:
		case IR::ValueOpcode::IEqual64:
		case IR::ValueOpcode::UGreaterThan64:
		case IR::ValueOpcode::INotEqual64:
		case IR::ValueOpcode::FPOrdEqual32:
		case IR::ValueOpcode::FPUnordEqual32:
		case IR::ValueOpcode::FPOrdNotEqual32:
		case IR::ValueOpcode::FPUnordNotEqual32:
		case IR::ValueOpcode::FPOrdLessThan32:
		case IR::ValueOpcode::FPUnordLessThan32:
		case IR::ValueOpcode::FPOrdGreaterThan32:
		case IR::ValueOpcode::FPUnordGreaterThan32:
		case IR::ValueOpcode::FPOrdLessThanEqual32:
		case IR::ValueOpcode::FPUnordLessThanEqual32:
		case IR::ValueOpcode::FPOrdGreaterThanEqual32:
		case IR::ValueOpcode::FPUnordGreaterThanEqual32:
		case IR::ValueOpcode::FPOrdEqual64:
		case IR::ValueOpcode::FPOrdLessThanEqual64:
		case IR::ValueOpcode::FPOrdGreaterThanEqual64:
		case IR::ValueOpcode::FPOrdNotEqual64:
		case IR::ValueOpcode::FPOrdLessThan64:
		case IR::ValueOpcode::FPOrdGreaterThan64:
		case IR::ValueOpcode::FPUnordEqual64:
		case IR::ValueOpcode::FPUnordNotEqual64:
		case IR::ValueOpcode::FPUnordLessThan64:
		case IR::ValueOpcode::FPUnordGreaterThan64:
		case IR::ValueOpcode::FPUnordLessThanEqual64:
		case IR::ValueOpcode::FPUnordGreaterThanEqual64:
		case IR::ValueOpcode::FPIsNan32:
		case IR::ValueOpcode::FPIsNan64:
		case IR::ValueOpcode::FPCmpClass32:
		case IR::ValueOpcode::FPCmpClass16: return true;
		default: return false;
	}
}

void EmitDirectInstruction(ValueEmitContext& ctx, const IR::Inst& inst) {
	using Op = IR::ValueOpcode;
	const auto op = inst.GetOpcode();
	if (ctx.half != 0) {
		bool share = IsAlwaysUniformAcrossHalves(op) ||
		             (op == Op::LoadAddressU32 && ctx.Memory(inst).kind == IR::ResourceKind::ScalarAddress);
		if (!share && op == Op::GetBuiltin && inst.Arg(0).IsImmediate()) {
			const auto kind = static_cast<IR::StageInputKind>(inst.Arg(0).U32());
			share = kind == IR::StageInputKind::WorkgroupId ||
			        kind == IR::StageInputKind::NumWorkgroups;
		}
		const bool is_ro_uniform_buf_load =
		    (op == Op::LoadBufferU32 || op == Op::LoadBufferU32x2 ||
		     op == Op::LoadBufferU32x3 || op == Op::LoadBufferU32x4 ||
		     op == Op::LoadBufferU8 || op == Op::LoadBufferU16) &&
		    ctx.Memory(inst).kind == IR::ResourceKind::Buffer && !ctx.Memory(inst).coherent &&
		    !ctx.Memory(inst).planning_only &&
		    ctx.Memory(inst).resource < ctx.state.program.info.buffers.size() &&
		    !ctx.state.program.info.buffers[ctx.Memory(inst).resource].written &&
		    !ctx.state.program.info.buffers[ctx.Memory(inst).resource].atomic &&
		    (ctx.state.program.info.buffers[ctx.Memory(inst).resource].packed_stride & (1u << 20u)) == 0u;
		if (!share && !ctx.state.program.dispatcher_fallback &&
		    (IsUniformValueOp(op) || is_ro_uniform_buf_load)) {
			bool all_uniform = true;
			for (size_t i = 0; i < inst.NumArgs(); ++i) {
				const auto* arg_inst = inst.Arg(i).Resolve().TryInstruction();
				if (arg_inst != nullptr &&
				    (arg_inst->Definition(0) == 0 || arg_inst->Definition(0) != arg_inst->Definition(1))) {
					all_uniform = false;
					break;
				}
			}
			share = all_uniform;
		}
		if (share) {
			// Whole-wave results, uniform scalar ALU, clocks and SMEM loads match in both halves.
			ctx.Define(inst, ctx.other_half->Result(inst));
			return;
		}
	}
	switch (op) {
#define VALUE_OPCODE(name, ...)                                                                    \
	case IR::ValueOpcode::name: return Invoke(Emit##name, ctx, inst);
#include "graphics/shader/recompiler/ir/opcodes/ValueOpcodes.inc"
#undef VALUE_OPCODE
		default: ctx.Fail(inst, "has no direct SPIR-V emitter");
	}
}

void EmitStructuredInstruction(ValueEmitContext& ctx, StructuredFunctionState& structured,
                               const IR::Inst& inst) {
	if (inst.GetOpcode() == IR::ValueOpcode::Phi) {
		const auto type = TypeId(ctx.state, inst.GetType());
		if (type == 0 || inst.NumArgs() == 0) {
			ctx.Fail(inst, "has no native SPIR-V representation");
		}
		for (size_t index = 0; index < inst.NumArgs(); index++) {
			const auto* predecessor = inst.PhiBlock(index);
			if (predecessor == nullptr || predecessor->Definition() == 0) {
				ctx.Fail(inst, "has a predecessor outside the structured function");
			}
		}
		structured.deferred_phis.push_back(
		    {ctx.state.builder.AddDeferredPhi(type, ctx.Result(inst), inst.NumArgs()), &inst,
		     ctx.half});
		return;
	}
	EmitDirectInstruction(ctx, inst);
}

void EmitDispatcherInstruction(ValueEmitContext& ctx, const DispatcherFunctionState& dispatcher,
                               const IR::Inst& inst) {
	if (inst.GetOpcode() == IR::ValueOpcode::Phi) {
		const auto type = TypeId(ctx.state, inst.GetType());
		if (type == 0) {
			ctx.Fail(inst, "cannot be loaded by the dispatcher");
		}
		ctx.state.builder.AddFunction(spv::OpLoad, type, ctx.Result(inst),
		                              dispatcher.spills[ctx.half].at(&inst));
		return;
	}
	EmitDirectInstruction(ctx, inst);
	if (const auto found = dispatcher.spills[ctx.half].find(&inst);
	    found != dispatcher.spills[ctx.half].end()) {
		ctx.state.builder.AddFunction(spv::OpStore, found->second,
		                              ctx.Def(IR::Value(const_cast<IR::Inst*>(&inst))));
	}
}

template <typename EmitInstruction>
void EmitBlock(ValueEmitContext& ctx, const IR::Block* block, EmitInstruction&& emit_instruction) {
	ctx.state.current_block = block;
	EmitLabel(ctx.state, block->Definition());
	bool emitted_non_phi = false;
	std::vector<const IR::Inst*> burst;
	for (auto it = block->begin(); it != block->end();) {
		const auto& inst = *it;
		if (inst.GetOpcode() == IR::ValueOpcode::Phi) {
			if (emitted_non_phi) {
				ctx.Fail(inst, "appears after a non-Phi instruction");
			}
		} else {
			emitted_non_phi = true;
		}
		// Coalesce consecutive ScalarAddress LoadAddressU32 (s_load_dwordx2..x16) into a single
		// BDA page-table lookup when they share base, offset and active mask.
		if (!ctx.state.program.dispatcher_fallback &&
		    inst.GetOpcode() == IR::ValueOpcode::LoadAddressU32) {
			const auto& m0 = ctx.Memory(inst);
			if (m0.kind == IR::ResourceKind::ScalarAddress && !m0.planning_only && !m0.coherent) {
				burst.clear();
				burst.push_back(&inst);
				auto next = std::next(it);
				while (next != block->end() && burst.size() < 16u &&
				       next->GetOpcode() == IR::ValueOpcode::LoadAddressU32) {
					const auto& mn = ctx.Memory(*next);
					if (mn.kind != IR::ResourceKind::ScalarAddress || mn.planning_only || mn.coherent ||
					    mn.address_is_full != m0.address_is_full ||
					    ((mn.offset & ~3u) != ((m0.offset & ~3u) + static_cast<uint32_t>(burst.size()) * 4u)) ||
					    next->Arg(0).Resolve() != inst.Arg(0).Resolve() ||
					    next->Arg(1).Resolve() != inst.Arg(1).Resolve() ||
					    next->Arg(2).Resolve() != inst.Arg(2).Resolve() ||
					    next->Arg(3).Resolve() != inst.Arg(3).Resolve()) {
						break;
					}
					burst.push_back(&*next);
					++next;
				}
				if (burst.size() >= 2u) {
					ctx.state.lane_half = 0;
					EmitScalarBdaBurst(ctx, burst);
					if (ctx.other_half != nullptr) {
						for (const auto* b: burst) {
							ctx.other_half->Define(*b, ctx.Result(*b));
						}
					}
					it = next;
					continue;
				}
			}
		}
		if (!ctx.state.program.dispatcher_fallback &&
		    inst.GetOpcode() == IR::ValueOpcode::ReadConstBuffer) {
			const auto& m0 = ctx.Memory(inst);
			if (!m0.planning_only && m0.kind != IR::ResourceKind::IndirectBuffer) {
				const auto off0 = inst.Arg(1).Resolve();
				burst.clear();
				burst.push_back(&inst);
				auto next = std::next(it);
				while (next != block->end() && burst.size() < 16u &&
				       next->GetOpcode() == IR::ValueOpcode::ReadConstBuffer) {
					const auto& mn = ctx.Memory(*next);
					if (mn.planning_only || mn.kind == IR::ResourceKind::IndirectBuffer ||
					    mn.resource != m0.resource ||
					    next->Arg(0).Resolve() != inst.Arg(0).Resolve()) {
						break;
					}
					const auto offn = next->Arg(1).Resolve();
					const uint32_t step_words = static_cast<uint32_t>(burst.size());
					if (off0.IsImmediate() && offn.IsImmediate()) {
						if (((offn.U32() >> 2u) + (mn.offset >> 2u)) !=
						    ((off0.U32() >> 2u) + (m0.offset >> 2u) + step_words)) {
							break;
						}
					} else if (offn != off0 || (mn.offset >> 2u) != (m0.offset >> 2u) + step_words) {
						break;
					}
					burst.push_back(&*next);
					++next;
				}
				if (burst.size() >= 2u) {
					ctx.state.lane_half = 0;
					EmitReadConstBufferBurst(ctx, burst);
					if (ctx.other_half != nullptr) {
						for (const auto* b: burst) {
							ctx.other_half->Define(*b, ctx.Result(*b));
						}
					}
					it = next;
					continue;
				}
			}
		}
		for (uint32_t half = 0; half < ctx.state.lane_count; half++) {
			auto& lane          = half == 0 ? ctx : *ctx.other_half;
			ctx.state.lane_half = half;
			if (half == 0 || (inst.GetOpcode() != IR::ValueOpcode::Barrier &&
			                  inst.GetOpcode() != IR::ValueOpcode::StoreCompletion &&
			                  inst.GetOpcode() != IR::ValueOpcode::DataCacheInvalidate &&
			                  inst.GetOpcode() != IR::ValueOpcode::MeshAllocate)) {
				emit_instruction(lane, inst);
			}
		}
		ctx.state.lane_half = 0;
		++it;
	}
}

void PatchStructuredPhis(ValueEmitContext& ctx, StructuredFunctionState& structured) {
	for (const auto& deferred: structured.deferred_phis) {
		auto& lane = deferred.half == 0 ? ctx : *ctx.other_half;
		for (size_t index = 0; index < deferred.instruction->NumArgs(); index++) {
			const auto* predecessor = deferred.instruction->PhiBlock(index);
			const auto  found       = structured.block_exit_labels.find(predecessor);
			if (found == structured.block_exit_labels.end()) {
				ctx.Fail(*deferred.instruction, "has a predecessor that was not emitted");
			}
			ctx.state.builder.PatchDeferredPhi(
			    deferred.phi, index, lane.Def(deferred.instruction->Arg(index)), found->second);
		}
	}
}

void EmitStructuredFunction(ValueEmitContext& ctx) {
	const auto& program = ctx.state.program;
	StructuredFunctionState structured;
	ctx.state.builder.AddFunction(spv::OpBranch, program.blocks.front()->Definition());
	for (size_t index = 0; index < program.blocks.size(); index++) {
		const auto* block = program.blocks[index];
		EmitBlock(ctx, block, [&](ValueEmitContext& lane, const IR::Inst& inst) {
			EmitStructuredInstruction(lane, structured, inst);
		});
		structured.block_exit_labels.emplace(block, ctx.state.current_label);
		EmitStructuredTerminator(ctx, block);
	}
	PatchStructuredPhis(ctx, structured);
}

void EmitDispatcherFunction(ValueEmitContext& ctx, const DispatcherFunctionState& dispatcher) {
	auto&       state = ctx.state;
	const auto* entry = state.program.blocks.front();
	state.builder.AddFunction(spv::OpBranch, entry->Definition());
	EmitBlock(ctx, entry, [&](ValueEmitContext& lane, const IR::Inst& inst) {
		EmitDispatcherInstruction(lane, dispatcher, inst);
	});
	const auto initial_pc     = EmitDispatcherNextPc(ctx, dispatcher, entry);
	const auto initial_parent = state.current_label;
	state.builder.AddFunction(spv::OpBranch, dispatcher.header_label);

	state.current_block = nullptr;
	EmitLabel(state, dispatcher.header_label);
	const auto pc      = state.builder.AllocateId();
	const auto next_pc = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpPhi, TypeU32(state), pc, initial_pc, initial_parent, next_pc,
	                          dispatcher.continue_label);
	const auto done = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpIEqual, TypeBool(state), done, pc,
	                          ConstantU32(ctx.state, UINT32_MAX));
	state.builder.AddFunction(spv::OpLoopMerge, dispatcher.merge_label, dispatcher.continue_label,
	                          spv::LoopControlMaskNone);
	state.builder.AddFunction(spv::OpBranchConditional, done, dispatcher.merge_label,
	                          dispatcher.select_label);

	EmitLabel(state, dispatcher.select_label);
	state.builder.AddFunction(spv::OpSelectionMerge, dispatcher.after_switch_label,
	                          spv::SelectionControlMaskNone);
	std::vector<uint32_t> words {spv::OpSwitch, pc, dispatcher.after_switch_label};
	for (size_t index = 1; index < state.program.blocks.size(); index++) {
		words.push_back(state.program.blocks[index]->id);
		words.push_back(state.program.blocks[index]->Definition());
	}
	state.builder.AddFunction(words);
	std::vector<uint32_t> next_pc_words {spv::OpPhi, TypeU32(state), next_pc,
	                                     ConstantU32(state, UINT32_MAX), dispatcher.select_label};

	for (size_t index = 1; index < state.program.blocks.size(); index++) {
		EmitBlock(ctx, state.program.blocks[index],
		          [&](ValueEmitContext& lane, const IR::Inst& inst) {
			          EmitDispatcherInstruction(lane, dispatcher, inst);
		          });
		const auto selected = EmitDispatcherNextPc(ctx, dispatcher, state.program.blocks[index]);
		next_pc_words.push_back(selected);
		next_pc_words.push_back(state.current_label);
		state.builder.AddFunction(spv::OpBranch, dispatcher.after_switch_label);
	}
	state.current_block = nullptr;
	EmitLabel(state, dispatcher.after_switch_label);
	state.builder.AddFunction(next_pc_words);
	state.builder.AddFunction(spv::OpBranch, dispatcher.continue_label);
	EmitLabel(state, dispatcher.continue_label);
	state.builder.AddFunction(spv::OpBranch, dispatcher.header_label);
	EmitLabel(state, dispatcher.merge_label);
	EmitReturn(ctx);
}

} // namespace

uint32_t TypeId(EmitterState& state, IR::Type type) {
	switch (type) {
		case IR::Type::U1: return TypeBool(state);
		case IR::Type::U8:
		case IR::Type::U16:
		case IR::Type::U32:
		case IR::Type::F16: return TypeU32(state);
		case IR::Type::U64: return TypeU64(state);
		case IR::Type::Bvh8Result: return TypeBvh8Result(state);
		case IR::Type::U32x2: return TypeU32Pair(state);
		case IR::Type::F32: return TypeF32(state);
		case IR::Type::F64: return TypeF64(state);
		case IR::Type::U32x3: return TypeU32Vector(state, 3);
		case IR::Type::U32x4: return TypeU32Vector(state, 4);
		case IR::Type::F32x2: return TypeF32Vector(state, 2);
		default: return 0;
	}
}

uint32_t ValueEmitContext::Def(IR::Value value) {
	value = value.Resolve();
	if (value.IsImmediate()) {
		switch (value.GetType()) {
			case IR::Type::U1: return ConstantBool(state, value.U1());
			case IR::Type::U8: return ConstantU32(state, value.U8());
			case IR::Type::U16: return ConstantU32(state, value.U16());
			case IR::Type::U32: return ConstantU32(state, value.U32());
			case IR::Type::U64: return ConstantU64(state, value.U64());
			case IR::Type::F16: return ConstantU32(state, value.F16Bits());
			case IR::Type::F32:
				return ConstantF32(state, std::bit_cast<uint32_t>(value.F32Value()));
			default: break;
		}
	}
	const auto* inst = value.ResolveInstruction();
	if (inst == nullptr) {
		Fail("direct SPIR-V emitter received a non-value argument");
	}
	if (dispatcher_spills != nullptr && state.current_block != nullptr &&
	    inst->Parent() != state.current_block) {
		if (const auto found = dispatcher_spills->find(inst); found != dispatcher_spills->end()) {
			if (const auto loaded = dispatcher_block_loads.find(inst);
			    loaded != dispatcher_block_loads.end() &&
			    loaded->second.first == state.current_label) {
				return loaded->second.second;
			}
			const auto id = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpLoad, TypeId(state, inst->GetType()), id,
			                          found->second);
			dispatcher_block_loads.insert_or_assign(inst, std::pair {state.current_label, id});
			return id;
		}
	}
	return Result(*inst);
}

uint32_t ValueEmitContext::Arg(const IR::Inst& inst, size_t index) {
	return Def(inst.Arg(index));
}

uint32_t ValueEmitContext::HalfArg(const IR::Inst& inst, size_t index, uint32_t lane_half) {
	return lane_half == half ? Arg(inst, index) : other_half->Arg(inst, index);
}

uint32_t ValueEmitContext::Ballot(IR::Value predicate) {
	const auto ballot_type = TypeU32Vector(state, 4);
	const auto scope       = ConstantU32(state, spv::ScopeSubgroup);
	const auto low         = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpGroupNonUniformBallot, ballot_type, low, scope,
	                          other_half == nullptr || half == 0 ? Def(predicate)
	                                                             : other_half->Def(predicate));
	if (other_half == nullptr) {
		return low;
	}
	const auto high      = state.builder.AllocateId();
	const auto low_word  = state.builder.AllocateId();
	const auto high_word = state.builder.AllocateId();
	const auto ballot    = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpGroupNonUniformBallot, ballot_type, high, scope,
	                          half == 1 ? Def(predicate) : other_half->Def(predicate));
	state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), low_word, low, 0);
	state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), high_word, high, 0);
	state.builder.AddFunction(spv::OpCompositeConstruct, ballot_type, ballot, low_word, high_word,
	                          ConstantU32(state, 0), ConstantU32(state, 0));
	return ballot;
}

uint32_t ValueEmitContext::FirstLane(uint32_t ballot) {
	// An empty ballot (EXEC zero) gives lane 0, which V_READFIRSTLANE reads on hardware. FindILsb
	// returns -1 for zero, unlike BallotFindLSB, whose result is then undefined.
	const auto first = [&](uint32_t word) {
		const auto bits = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), bits, ballot, word);
		return std::pair {bits, EmitGlsl<GLSLstd450FindILsb, IR::Type::U32>(state, bits)};
	};
	const auto [low, low_first] = first(0);
	if (state.program.wave_size == 32u) {
		return EmitGlsl<GLSLstd450SMax, IR::Type::U32>(state, low_first, ConstantU32(state, 0));
	}
	const auto high_first = first(1).second;
	const auto high_lane  = EmitGlsl<GLSLstd450SMax, IR::Type::U32>(
	    state, EmitBinaryU32(state, spv::OpBitwiseOr, high_first, ConstantU32(state, 32)),
	    ConstantU32(state, 0));
	return Select(state, TypeU32(state),
	              Binary(state, spv::OpINotEqual, TypeBool(state), low, ConstantU32(state, 0)),
	              low_first, high_lane);
}

uint32_t ValueEmitContext::Shuffle(const IR::Inst& inst, size_t index, uint32_t lane) {
	const auto type  = TypeId(state, inst.Arg(index).GetType());
	const auto scope = ConstantU32(state, spv::ScopeSubgroup);
	const auto low   = state.builder.AllocateId();
	if (other_half == nullptr) {
		state.builder.AddFunction(spv::OpGroupNonUniformShuffle, type, low, scope, Arg(inst, index),
		                          lane);
		return low;
	}
	const auto physical_lane =
	    EmitBinaryU32(state, spv::OpBitwiseAnd, lane, ConstantU32(state, 31));
	const auto high          = state.builder.AllocateId();
	const auto in_high       = state.builder.AllocateId();
	const auto value         = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpGroupNonUniformShuffle, type, low, scope,
	                          HalfArg(inst, index, 0), physical_lane);
	state.builder.AddFunction(spv::OpGroupNonUniformShuffle, type, high, scope,
	                          HalfArg(inst, index, 1), physical_lane);
	state.builder.AddFunction(spv::OpINotEqual, TypeBool(state), in_high,
	                          EmitBinaryU32(state, spv::OpBitwiseAnd, lane, ConstantU32(state, 32)),
	                          ConstantU32(state, 0));
	state.builder.AddFunction(spv::OpSelect, type, value, in_high, high, low);
	return value;
}

uint32_t ValueEmitContext::Result(const IR::Inst& inst) {
	if (const auto id = inst.Definition(half); id != 0) {
		return id;
	}
	const auto id = state.builder.AllocateId();
	inst.SetDefinition(half, id);
	return id;
}

uint32_t ValueEmitContext::Define(const IR::Inst& inst, uint32_t value) {
	if (const auto id = inst.Definition(half); id != 0) {
		if (id != value) {
			state.builder.AddFunction(spv::OpCopyObject, TypeId(state, inst.GetType()),
			                          id, value);
		}
		return id;
	}
	inst.SetDefinition(half, value);
	return value;
}

uint32_t ValueEmitContext::ResourceIndex(IR::Value value, IR::ValueOpcode opcode) {
	const auto* inst = value.ResolveInstruction();
	if (inst == nullptr || inst->GetOpcode() != opcode) {
		Fail("typed resource handle has the wrong producer");
	}
	return inst->Flags<uint32_t>();
}

const IR::Inst* ValueEmitContext::ImageAddress(IR::Value value) {
	const auto* inst = value.ResolveInstruction();
	if (inst == nullptr || inst->GetOpcode() != IR::ValueOpcode::MakeImageAddress) {
		Fail("typed image address was not constructed by MakeImageAddress");
	}
	return inst;
}

const IR::MemoryInfo& ValueEmitContext::Memory(const IR::Inst& inst) const {
	return state.program.memory_info.at(inst.Flags<IR::MemoryFlags>().index);
}

const IR::ExportInfo& ValueEmitContext::Export(const IR::Inst& inst) const {
	return state.program.export_info.at(inst.Flags<IR::ExportFlags>().index);
}

[[noreturn]] void ValueEmitContext::Fail(const char* reason) const {
	EXIT("SPIR-V emission failed: hash=0x%016" PRIx64 " stage=%u reason=%s\n",
	     state.program.shader_hash, static_cast<unsigned>(state.program.stage), reason);
	std::abort();
}

[[noreturn]] void ValueEmitContext::Fail(const IR::Inst& inst, const char* reason) const {
	EXIT("SPIR-V emission failed: hash=0x%016" PRIx64 " stage=%u opcode=%s reason=%s\n",
	     state.program.shader_hash, static_cast<unsigned>(state.program.stage),
	     IR::ValueOpcodeName(inst.GetOpcode()), reason);
	std::abort();
}

void EmitProgram(EmitterState& state) {
	const auto&      program = state.program;
	ValueEmitContext ctx(state);
	ValueEmitContext high(state);
	if (state.lane_count == 2) {
		ctx.other_half  = &high;
		high.other_half = &ctx;
		high.half       = 1;
	}
	std::optional<DispatcherFunctionState> dispatcher;
	if (state.program.stage == ShaderType::Pixel && state.program.info.pixel_valid_mask) {
		state.pixel_valid_mask_variable = state.builder.AllocateId();
		state.builder.AddName(state.pixel_valid_mask_variable, "pixel_valid_mask_active");
	}
	for (const auto* block: program.blocks) {
		// Re-emission may use a different host subgroup width and ID allocation order.
		for (const auto& inst: *block) {
			inst.ResetDefinitions();
		}
		block->SetDefinition(state.builder.AllocateId());
	}
	if (state.program.dispatcher_fallback) {
		auto& dispatch = dispatcher.emplace();
		// Allocate both halves in program order so the SPIR-V is identical across runs.
		const auto add_spill = [&](const IR::Inst* inst) {
			for (uint32_t half = 0; half < state.lane_count; half++) {
				dispatch.spills[half].emplace(inst, state.builder.AllocateId());
			}
		};
		for (const auto* block: program.blocks) {
			for (const auto& inst: *block) {
				if (inst.GetOpcode() != IR::ValueOpcode::Phi) {
					continue;
				}
				if (SpillPointerType(ctx, inst.GetType()) == 0) {
					ctx.Fail(inst, "cannot be stored by the dispatcher");
					break;
				}
				add_spill(&inst);
			}
		}
		const auto mark_cross_block = [&](IR::Value value, const IR::Block* consumer) {
			value                  = value.Resolve();
			const auto* definition = value.TryInstruction();
			if (definition == nullptr || definition->Parent() == consumer ||
			    definition->Parent() == program.blocks.front()) {
				return;
			}
			if (SpillPointerType(ctx, definition->GetType()) == 0) {
				ctx.Fail(*definition, "cannot be stored by the dispatcher");
				return;
			}
			if (!dispatch.spills[0].contains(definition)) {
				add_spill(definition);
			}
		};
		for (const auto* block: program.blocks) {
			for (const auto& inst: *block) {
				for (size_t index = 0; index < inst.NumArgs(); index++) {
					const auto* consumer =
					    inst.GetOpcode() == IR::ValueOpcode::Phi ? inst.PhiBlock(index) : block;
					mark_cross_block(inst.Arg(index), consumer);
				}
			}
		}
		dispatch.header_label       = state.builder.AllocateId();
		dispatch.select_label       = state.builder.AllocateId();
		dispatch.after_switch_label = state.builder.AllocateId();
		dispatch.continue_label     = state.builder.AllocateId();
		dispatch.merge_label        = state.builder.AllocateId();
		ctx.dispatcher_spills       = &dispatch.spills[0];
		high.dispatcher_spills      = &dispatch.spills[1];
	}
	DefineGetBdaPointer(state);
	DefineIndirectBufferLoads(ctx);
	DefineBvhIntersect(state);
	DefineTrinityFunctions(state);
	if (program.info.uses_swizzle) {
		ctx.scratch_u32_variable = state.builder.AllocateId();
		if (state.lane_count == 2) {
			high.scratch_u32_variable = state.builder.AllocateId();
		}
	}
	state.builder.AddFunction(spv::OpFunction, TypeVoid(state),
	                          state.mesh_guest_func != 0 ? state.mesh_guest_func : state.main_func,
	                          spv::FunctionControlMaskNone, TypeFunction(state));
	EmitLabel(state, state.entry_label);
	{
		uint32_t max_burst = 0;
		for (const auto* block: program.blocks) {
			for (auto it = block->begin(); it != block->end();) {
				const auto op = it->GetOpcode();
				if (state.program.info.uses_dma && op == IR::ValueOpcode::LoadAddressU32) {
					const auto& m0 = ctx.Memory(*it);
					if (m0.kind != IR::ResourceKind::ScalarAddress || m0.planning_only || m0.coherent) {
						++it; continue;
					}
					uint32_t len = 1u;
					auto next = std::next(it);
					while (next != block->end() && len < 16u &&
					       next->GetOpcode() == IR::ValueOpcode::LoadAddressU32) {
						const auto& mn = ctx.Memory(*next);
						if (mn.kind != IR::ResourceKind::ScalarAddress || mn.planning_only ||
						    mn.coherent || mn.address_is_full != m0.address_is_full ||
						    (mn.offset & ~3u) != ((m0.offset & ~3u) + len * 4u) ||
						    next->Arg(0).Resolve() != it->Arg(0).Resolve() ||
						    next->Arg(1).Resolve() != it->Arg(1).Resolve() ||
						    next->Arg(2).Resolve() != it->Arg(2).Resolve() ||
						    next->Arg(3).Resolve() != it->Arg(3).Resolve()) {
							break;
						}
						++len; ++next;
					}
					if (len >= 2u && len > max_burst) max_burst = len;
					it = next;
				} else if (!state.profile.robust_buffer_access && op == IR::ValueOpcode::ReadConstBuffer) {
					const auto& m0 = ctx.Memory(*it);
					if (m0.planning_only || m0.kind == IR::ResourceKind::IndirectBuffer) {
						++it; continue;
					}
					const auto off0 = it->Arg(1).Resolve();
					uint32_t len = 1u;
					auto next = std::next(it);
					while (next != block->end() && len < 16u &&
					       next->GetOpcode() == IR::ValueOpcode::ReadConstBuffer) {
						const auto& mn = ctx.Memory(*next);
						if (mn.planning_only || mn.kind == IR::ResourceKind::IndirectBuffer ||
						    mn.resource != m0.resource ||
						    next->Arg(0).Resolve() != it->Arg(0).Resolve()) {
							break;
						}
						const auto offn = next->Arg(1).Resolve();
						if (off0.IsImmediate() && offn.IsImmediate()) {
							if (((offn.U32() >> 2u) + (mn.offset >> 2u)) !=
							    ((off0.U32() >> 2u) + (m0.offset >> 2u) + len)) break;
						} else if (offn != off0 || (mn.offset >> 2u) != (m0.offset >> 2u) + len) {
							break;
						}
						++len; ++next;
					}
					if (len >= 2u && len > max_burst) max_burst = len;
					it = next;
				} else {
					++it;
				}
			}
		}
		if (max_burst >= 2u) {
			state.bda_burst_scratch_var = state.builder.AllocateId();
			state.builder.AddFunction(
			    spv::OpVariable,
			    TypeU32ArrayPointer(state, spv::StorageClassFunction, max_burst),
			    state.bda_burst_scratch_var, spv::StorageClassFunction);
		}
	}
	if (state.program.info.function_lds) {
		state.builder.AddFunction(
		    spv::OpVariable,
		    TypeU32ArrayPointer(state, spv::StorageClassFunction, LdsDwordCount(state)),
		    state.lds_variable, spv::StorageClassFunction);
	}
	if (state.program.info.function_scratch) {
		for (uint32_t half = 0; half < state.lane_count; half++) {
			state.builder.AddFunction(
			    spv::OpVariable,
			    TypeU32ArrayPointer(state, spv::StorageClassFunction, state.program.scratch_dwords),
			    state.scratch_variable[half], spv::StorageClassFunction);
		}
	}
	if (state.pixel_valid_mask_variable != 0) {
		state.builder.AddFunction(spv::OpVariable,
		                          TypePointer(state, spv::StorageClassFunction, TypeU32(state)),
		                          state.pixel_valid_mask_variable, spv::StorageClassFunction);
	}
	for (uint32_t half = 0; half < state.lane_count; half++) {
		auto& lane = half == 0 ? ctx : high;
		if (state.program.dispatcher_fallback) {
			for (const auto* block: program.blocks) {
				for (const auto& inst: *block) {
					if (const auto found = dispatcher->spills[half].find(&inst);
					    found != dispatcher->spills[half].end()) {
						state.builder.AddFunction(spv::OpVariable,
						                          SpillPointerType(lane, inst.GetType()),
						                          found->second, spv::StorageClassFunction);
					}
				}
			}
		}
		if (lane.scratch_u32_variable != 0) {
			state.builder.AddFunction(spv::OpVariable,
			                          TypePointer(state, spv::StorageClassFunction, TypeU32(state)),
			                          lane.scratch_u32_variable, spv::StorageClassFunction);
		}
	}
	if (state.gds_variable != 0) {
		state.gds_length = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpArrayLength, TypeU32(state), state.gds_length,
		                          state.gds_variable, 0);
	}
	if (state.pixel_valid_mask_variable != 0) {
		state.builder.AddFunction(spv::OpStore, state.pixel_valid_mask_variable,
		                          ConstantU32(state, 1));
	}
	if (state.lds_storage_class == spv::StorageClassStorageBuffer && state.lds_variable != 0) {
		const auto group_x = EmitInputComponentU32(state, IR::StageInputKind::WorkgroupId, 0);
		const auto group_y = EmitInputComponentU32(state, IR::StageInputKind::WorkgroupId, 1);
		const auto group_z = EmitInputComponentU32(state, IR::StageInputKind::WorkgroupId, 2);
		const auto count_x = EmitInputComponentU32(state, IR::StageInputKind::NumWorkgroups, 0);
		const auto count_y = EmitInputComponentU32(state, IR::StageInputKind::NumWorkgroups, 1);
		const auto row = EmitAddU32(state, group_y, EmitBinaryU32(state, spv::OpIMul, group_z, count_y));
		const auto index = EmitAddU32(state, group_x, EmitBinaryU32(state, spv::OpIMul, row, count_x));
		state.lds_base_dwords = EmitBinaryU32(state, spv::OpIMul, index,
		                                     ConstantU32(state, LdsDwordCount(state)));
	}
	EmitMemoryBindings(state);
	if (program.blocks.empty()) {
		EmitReturn(ctx);
	} else if (state.program.dispatcher_fallback) {
		EmitDispatcherFunction(ctx, *dispatcher);
	} else {
		EmitStructuredFunction(ctx);
	}
	state.builder.AddFunction(spv::OpFunctionEnd);
	state.current_block = nullptr;
	if (state.program.stage == ShaderType::Mesh) {
		EmitMeshEntryPoint(state);
	}
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter
