#include <bit>
#include "graphics/shader/recompiler/ir/passes/CommonSubexpressionElimination.h"

#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::IR {
namespace {

bool IsCommutative(ValueOpcode op) {
	switch (op) {
		case ValueOpcode::IAdd32:
		case ValueOpcode::IAdd64:
		case ValueOpcode::IMul32:
		case ValueOpcode::SMulHi:
		case ValueOpcode::UMulHi:
		case ValueOpcode::BitwiseAnd32:
		case ValueOpcode::BitwiseAnd64:
		case ValueOpcode::BitwiseOr32:
		case ValueOpcode::BitwiseXor32:
		case ValueOpcode::SMin32:
		case ValueOpcode::SMax32:
		case ValueOpcode::UMin32:
		case ValueOpcode::UMax32:
		case ValueOpcode::IEqual32:
		case ValueOpcode::IEqual64:
		case ValueOpcode::INotEqual32:
		case ValueOpcode::INotEqual64:
		case ValueOpcode::LogicalAnd:
		case ValueOpcode::LogicalOr:
		case ValueOpcode::LogicalXor:
		case ValueOpcode::FPAdd32:
		case ValueOpcode::FPAdd64:
		case ValueOpcode::FPMul32:
		case ValueOpcode::FPMul64:
		case ValueOpcode::FPOrdEqual32:
		case ValueOpcode::FPOrdEqual64:
		case ValueOpcode::FPUnordEqual32:
		case ValueOpcode::FPUnordEqual64:
		case ValueOpcode::FPOrdNotEqual32:
		case ValueOpcode::FPOrdNotEqual64:
		case ValueOpcode::FPUnordNotEqual32:
		case ValueOpcode::FPUnordNotEqual64: return true;
		default: return false;
	}
}

bool IsPureCseOpcode(ValueOpcode op) {
	switch (op) {
		case ValueOpcode::GetUserData:
		case ValueOpcode::GetDispatchThreadExtent:
		case ValueOpcode::GetShaderBase:
		case ValueOpcode::GetBuiltin:
		case ValueOpcode::GetSrtResource:
		case ValueOpcode::GetBufferResource:
		case ValueOpcode::GetBufferResourceIndex:
		case ValueOpcode::GetAddressResource:
		case ValueOpcode::GetScratchResource:
		case ValueOpcode::GetImageResource:
		case ValueOpcode::GetSamplerResource:
		case ValueOpcode::MakeImageAddress:
		case ValueOpcode::BitCastU16F16:
		case ValueOpcode::BitCastF16U16:
		case ValueOpcode::BitCastU32F32:
		case ValueOpcode::BitCastF32U32:
		case ValueOpcode::BitCastU64F64:
		case ValueOpcode::BitCastF64U64:
		case ValueOpcode::ConvertU16U32:
		case ValueOpcode::ConvertU32U16:
		case ValueOpcode::ConvertU8U32:
		case ValueOpcode::ConvertU32U8:
		case ValueOpcode::ConvertF32F16:
		case ValueOpcode::ConvertF16F32:
		case ValueOpcode::ConvertS32F32:
		case ValueOpcode::ConvertU32F32:
		case ValueOpcode::ConvertF32S32:
		case ValueOpcode::ConvertF64S32:
		case ValueOpcode::ConvertF32F64:
		case ValueOpcode::ConvertF64F32:
		case ValueOpcode::ConvertF32U32:
		case ValueOpcode::ConvertF64U32:
		case ValueOpcode::CompositeConstructU64:
		case ValueOpcode::CompositeConstructU32x2:
		case ValueOpcode::CompositeConstructU32x3:
		case ValueOpcode::CompositeConstructF32x2:
		case ValueOpcode::CompositeConstructU32x4:
		case ValueOpcode::CompositeExtractU64:
		case ValueOpcode::CompositeExtractU32x2:
		case ValueOpcode::CompositeExtractU32x3:
		case ValueOpcode::CompositeExtractU32x4:
		case ValueOpcode::PackHalf2x16:
		case ValueOpcode::PackSnorm2x16:
		case ValueOpcode::PackUnorm2x16:
		case ValueOpcode::PackFloat2x16Rtz:
		case ValueOpcode::FPAbs32:
		case ValueOpcode::FPNeg32:
		case ValueOpcode::FPSaturate32:
		case ValueOpcode::BitFieldInsert:
		case ValueOpcode::BitFieldUExtract:
		case ValueOpcode::BitFieldSExtract:
		case ValueOpcode::WqmU64:
		case ValueOpcode::SelectU1:
		case ValueOpcode::SelectU32:
		case ValueOpcode::SelectF32:
		case ValueOpcode::SelectF64:
		case ValueOpcode::IAdd32:
		case ValueOpcode::IAdd64:
		case ValueOpcode::ISub32:
		case ValueOpcode::ISub64:
		case ValueOpcode::IMul32:
		case ValueOpcode::UDiv32:
		case ValueOpcode::SMulHi:
		case ValueOpcode::UMulHi:
		case ValueOpcode::IAbs32:
		case ValueOpcode::ShiftLeftLogical32:
		case ValueOpcode::ShiftLeftLogical64:
		case ValueOpcode::ShiftRightLogical32:
		case ValueOpcode::ShiftRightLogical64:
		case ValueOpcode::ShiftRightArithmetic32:
		case ValueOpcode::ShiftRightArithmetic64:
		case ValueOpcode::BitwiseAnd32:
		case ValueOpcode::BitwiseAnd64:
		case ValueOpcode::BitwiseOr32:
		case ValueOpcode::BitwiseXor32:
		case ValueOpcode::BitwiseNot32:
		case ValueOpcode::BitReverse32:
		case ValueOpcode::BitCount32:
		case ValueOpcode::FindUMsb32:
		case ValueOpcode::FindILsb32:
		case ValueOpcode::SMin32:
		case ValueOpcode::UMin32:
		case ValueOpcode::SMax32:
		case ValueOpcode::UMax32:
		case ValueOpcode::SMinTri32:
		case ValueOpcode::UMinTri32:
		case ValueOpcode::SMaxTri32:
		case ValueOpcode::UMaxTri32:
		case ValueOpcode::SMedTri32:
		case ValueOpcode::UMedTri32:
		case ValueOpcode::SLessThan32:
		case ValueOpcode::SLessThan64:
		case ValueOpcode::SLessThanEqual64:
		case ValueOpcode::ULessThanEqual64:
		case ValueOpcode::UGreaterThanEqual64:
		case ValueOpcode::ULessThan32:
		case ValueOpcode::ULessThan64:
		case ValueOpcode::IEqual32:
		case ValueOpcode::IEqual64:
		case ValueOpcode::SLessThanEqual32:
		case ValueOpcode::ULessThanEqual32:
		case ValueOpcode::SGreaterThan32:
		case ValueOpcode::UGreaterThan32:
		case ValueOpcode::UGreaterThan64:
		case ValueOpcode::INotEqual32:
		case ValueOpcode::INotEqual64:
		case ValueOpcode::SGreaterThanEqual32:
		case ValueOpcode::UGreaterThanEqual32:
		case ValueOpcode::LogicalOr:
		case ValueOpcode::LogicalAnd:
		case ValueOpcode::LogicalXor:
		case ValueOpcode::LogicalNot:
		case ValueOpcode::FPOrdEqual32:
		case ValueOpcode::FPOrdEqual64:
		case ValueOpcode::FPOrdLessThanEqual64:
		case ValueOpcode::FPOrdGreaterThanEqual64:
		case ValueOpcode::FPOrdNotEqual64:
		case ValueOpcode::FPOrdLessThan64:
		case ValueOpcode::FPOrdGreaterThan64:
		case ValueOpcode::FPUnordEqual64:
		case ValueOpcode::FPUnordNotEqual64:
		case ValueOpcode::FPUnordLessThan64:
		case ValueOpcode::FPUnordGreaterThan64:
		case ValueOpcode::FPUnordLessThanEqual64:
		case ValueOpcode::FPUnordGreaterThanEqual64:
		case ValueOpcode::FPUnordEqual32:
		case ValueOpcode::FPOrdNotEqual32:
		case ValueOpcode::FPUnordNotEqual32:
		case ValueOpcode::FPOrdLessThan32:
		case ValueOpcode::FPUnordLessThan32:
		case ValueOpcode::FPOrdGreaterThan32:
		case ValueOpcode::FPUnordGreaterThan32:
		case ValueOpcode::FPOrdLessThanEqual32:
		case ValueOpcode::FPUnordLessThanEqual32:
		case ValueOpcode::FPOrdGreaterThanEqual32:
		case ValueOpcode::FPUnordGreaterThanEqual32:
		case ValueOpcode::FPIsNan32:
		case ValueOpcode::FPIsNan64:
		case ValueOpcode::FPCmpClass32:
		case ValueOpcode::FPCmpClass16:
		case ValueOpcode::FPAdd32:
		case ValueOpcode::FPSub32:
		case ValueOpcode::FPFma32:
		case ValueOpcode::FPMad32:
		case ValueOpcode::FPMul32:
		case ValueOpcode::FPAdd64:
		case ValueOpcode::FPMul64:
		case ValueOpcode::FPFma64:
		case ValueOpcode::FPRecip64:
		case ValueOpcode::FPMin32:
		case ValueOpcode::FPMax32:
		case ValueOpcode::FPMin64:
		case ValueOpcode::FPMax64:
		case ValueOpcode::FPMinTri32:
		case ValueOpcode::FPMaxTri32:
		case ValueOpcode::FPMedTri32:
		case ValueOpcode::FPRecip32:
		case ValueOpcode::FPRecipIFlag32:
		case ValueOpcode::FPRecipSqrt32:
		case ValueOpcode::FPSqrt:
		case ValueOpcode::FPSin:
		case ValueOpcode::FPCos:
		case ValueOpcode::FPExp2:
		case ValueOpcode::FPLog2:
		case ValueOpcode::FPLdexp:
		case ValueOpcode::FPRoundEven32:
		case ValueOpcode::FPFloor32:
		case ValueOpcode::FPCeil32:
		case ValueOpcode::FPTrunc32:
		case ValueOpcode::FPFloor64:
		case ValueOpcode::FPCeil64:
		case ValueOpcode::FPTrunc64:
		case ValueOpcode::FPFract32:
		case ValueOpcode::FPFract64:
		case ValueOpcode::LaneId:
		case ValueOpcode::GetAttribute:
		case ValueOpcode::GetAttributeF16:
		case ValueOpcode::GetInterpolationParameter: return true;
		default: return false;
	}
}

struct ValueToken {
	uint64_t raw = 0;
	uint8_t  type = 0;
	bool     is_imm = false;

	bool operator==(const ValueToken&) const = default;
};

ValueToken MakeToken(Value v) {
	v = v.Resolve();
	ValueToken t;
	t.type   = static_cast<uint8_t>(v.GetType());
	t.is_imm = v.IsImmediate();
	if (t.is_imm) {
		switch (v.GetType()) {
			case Type::Void: t.raw = 0; break;
			case Type::U1: t.raw = v.U1() ? 1u : 0u; break;
			case Type::U8: t.raw = v.U8(); break;
			case Type::U16: t.raw = v.U16(); break;
			case Type::U32: t.raw = v.U32(); break;
			case Type::U64: t.raw = v.U64(); break;
			case Type::F16: t.raw = v.F16Bits(); break;
			case Type::F32: t.raw = std::bit_cast<uint32_t>(v.F32Value()); break;
			case Type::ScalarReg: t.raw = static_cast<uint64_t>(v.ScalarRegister()); break;
			case Type::VectorReg: t.raw = static_cast<uint64_t>(v.VectorRegister()); break;
			default: t.raw = 0; break;
		}
	} else {
		t.raw = reinterpret_cast<uintptr_t>(v.TryInstruction());
	}
	return t;
}

struct ExprKey {
	ValueOpcode              opcode = ValueOpcode::Void;
	uint64_t                 flags  = 0;
	uint8_t                  argc   = 0;
	std::array<ValueToken, 13> args {};

	bool operator==(const ExprKey& other) const noexcept {
		if (opcode != other.opcode || flags != other.flags || argc != other.argc) return false;
		for (uint8_t i = 0; i < argc; ++i) {
			if (!(args[i] == other.args[i])) return false;
		}
		return true;
	}
};

struct ExprKeyHash {
	size_t operator()(const ExprKey& k) const noexcept {
		uint64_t h = static_cast<uint64_t>(k.opcode) * 0x9e3779b97f4a7c15ull;
		h ^= k.flags * 0xbf58476d1ce4e5b9ull;
		h = (h ^ (h >> 30u)) * 0x94d049bb133111ebull;
		for (uint8_t i = 0; i < k.argc; ++i) {
			uint64_t w = k.args[i].raw ^ (uint64_t {k.args[i].type} << 56u) ^
			             (uint64_t {k.args[i].is_imm} << 63u);
			h ^= w + 0x9e3779b97f4a7c15ull + (h << 6u) + (h >> 2u);
		}
		return static_cast<size_t>(h);
	}
};

// Cooper-Harvey-Kennedy immediate dominator tree.
struct DomTree {
	std::vector<Block*>               rpo;
	std::unordered_map<Block*, int>   rpo_index;
	std::vector<int>                  idom;
	std::vector<std::vector<int>>     children;
};

DomTree BuildDomTree(const BlockList& blocks) {
	DomTree tree;
	if (blocks.empty()) return tree;

	// Compute RPO
	std::unordered_set<Block*>             visited {blocks.front()};
	std::vector<std::pair<Block*, size_t>> stack {{blocks.front(), 0}};
	while (!stack.empty()) {
		auto& [block, next] = stack.back();
		const auto succs = block->ImmSuccessors();
		if (next < succs.size()) {
			if (auto* succ = succs[next++]; succ != nullptr && visited.insert(succ).second) {
				stack.push_back({succ, 0});
			}
			continue;
		}
		tree.rpo.push_back(block);
		stack.pop_back();
	}
	std::ranges::reverse(tree.rpo);
	const int n = static_cast<int>(tree.rpo.size());
	tree.rpo_index.reserve(n);
	for (int i = 0; i < n; ++i) tree.rpo_index.emplace(tree.rpo[i], i);

	tree.idom.assign(n, -1);
	tree.idom[0] = 0;

	const auto intersect = [&](int b1, int b2) {
		while (b1 != b2) {
			while (b1 > b2) b1 = tree.idom[b1];
			while (b2 > b1) b2 = tree.idom[b2];
		}
		return b1;
	};

	bool changed = true;
	while (changed) {
		changed = false;
		for (int i = 1; i < n; ++i) {
			int new_idom = -1;
			for (auto* pred: tree.rpo[i]->ImmPredecessors()) {
				const auto found = tree.rpo_index.find(pred);
				if (found == tree.rpo_index.end()) continue;
				const int p = found->second;
				if (tree.idom[p] == -1) continue;
				new_idom = new_idom == -1 ? p : intersect(p, new_idom);
			}
			if (new_idom != -1 && new_idom != tree.idom[i]) {
				tree.idom[i] = new_idom;
				changed      = true;
			}
		}
	}

	tree.children.resize(n);
	for (int i = 1; i < n; ++i) {
		if (tree.idom[i] >= 0) tree.children[tree.idom[i]].push_back(i);
	}
	return tree;
}

} // namespace

void EliminateCommonSubexpressions(Program& program) {
	if (program.blocks.empty()) return;
	const auto dom = BuildDomTree(program.blocks);
	if (dom.rpo.empty()) return;

	std::unordered_map<ExprKey, Inst*, ExprKeyHash> table;
	table.reserve(program.blocks.size() * 8u);
	std::vector<ExprKey> undo;
	undo.reserve(256u);

	struct Frame {
		int    node;
		size_t mark;
		bool   entered;
	};
	std::vector<Frame> stack;
	stack.reserve(dom.rpo.size());
	stack.push_back({0, 0, false});

	std::vector<Inst*> to_erase;
	while (!stack.empty()) {
		auto& frame = stack.back();
		if (frame.entered) {
			while (undo.size() > frame.mark) {
				table.erase(undo.back());
				undo.pop_back();
			}
			stack.pop_back();
			continue;
		}
		frame.entered = true;
		frame.mark    = undo.size();
		auto* block   = dom.rpo[frame.node];
		for (auto& inst: *block) {
			const auto op = inst.GetOpcode();
			if (!IsPureCseOpcode(op) || inst.NumArgs() > 13u) continue;
			// Do not merge planning-only or dead instructions that carry external handles.
			if (!inst.HasUses()) continue;
			ExprKey key;
			key.opcode = op;
			key.flags  = inst.Flags<uint64_t>();
			key.argc   = static_cast<uint8_t>(inst.NumArgs());
			for (uint8_t i = 0; i < key.argc; ++i) {
				key.args[i] = MakeToken(inst.Arg(i));
			}
			if (IsCommutative(op) && key.argc == 2u) {
				if (key.args[1].is_imm < key.args[0].is_imm ||
				    (key.args[1].is_imm == key.args[0].is_imm &&
				     key.args[1].raw < key.args[0].raw)) {
					std::swap(key.args[0], key.args[1]);
				}
			}
			const auto [it, inserted] = table.try_emplace(key, &inst);
			if (inserted) {
				undo.push_back(key);
			} else {
				inst.ReplaceUsesWith(Value(it->second), false);
				to_erase.push_back(&inst);
			}
		}
		for (const int child: dom.children[frame.node]) {
			stack.push_back({child, 0, false});
		}
	}

	if (!to_erase.empty()) {
		std::unordered_set<const Inst*> dead(to_erase.begin(), to_erase.end());
		for (auto* block: program.blocks) {
			auto& insts = block->Instructions();
			for (auto it = insts.begin(); it != insts.end();) {
				if (dead.contains(&*it)) {
					it->Invalidate();
					it = insts.erase(it);
				} else {
					++it;
				}
			}
		}
	}
}

} // namespace Libs::Graphics::ShaderRecompiler::IR
