#pragma once

#include "graphics/shader/recompiler/ir/ShaderIR.h"

namespace Libs::Graphics::ShaderRecompiler::IR {

void EliminateCommonSubexpressions(Program& program);

} // namespace Libs::Graphics::ShaderRecompiler::IR
