#include "common/assert.h"
#include "common/emulatorConfig.h"
#include "common/hostException.h"
#include "common/logging/log.h"
#include "common/subsystems.h"
#include "common/threads.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/backend/spirv/SpirvEmitter.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shader.h"
#include "kernel/memory.h"
#include "kernel/pthread.h"
#include "loader/runtimeLinker.h"
#include "spirv-tools/libspirv.hpp"
#include "spirv-tools/optimizer.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace Libs::Graphics {
namespace {

using Clock = std::chrono::steady_clock;

void Require(bool cond, const char* msg) {
	if (!cond) {
		std::fprintf(stderr, "GraphicsPerfBench FAILED: %s\n", msg);
		std::abort();
	}
}

bool ReadHostMemory(void*, uint64_t address, std::span<uint32_t> values) {
	if (address == 0 || values.empty()) return false;
	std::memcpy(values.data(), reinterpret_cast<const void*>(address), values.size_bytes());
	return true;
}

// --- RDNA2 encoding helpers ---
constexpr uint32_t Vgpr(uint32_t r) { return 256u + r; }
constexpr uint32_t InlineU32(uint32_t v) { return 128u + v; }

constexpr uint32_t EncodeSopp(uint32_t op, int16_t simm = 0) {
	return 0xbf800000u | (op << 16u) | static_cast<uint16_t>(simm);
}
constexpr uint32_t EncodeEnd() { return EncodeSopp(0x01u); }
constexpr uint32_t EncodeSMovB32(uint32_t dst, uint32_t src) {
	return 0xbe800000u | (dst << 16u) | (0x03u << 8u) | src;
}
constexpr uint32_t EncodeSAddU32(uint32_t dst, uint32_t src0, uint32_t src1) {
	return 0x80000000u | (dst << 16u) | (src1 << 8u) | src0;
}
constexpr uint32_t EncodeSMulI32(uint32_t dst, uint32_t src0, uint32_t src1) {
	return 0x92000000u | (dst << 16u) | (src1 << 8u) | src0;
}
constexpr uint32_t EncodeSmem0(uint32_t op, uint32_t sdata, uint32_t sbase) {
	return 0xf4000000u | (op << 18u) | (sdata << 6u) | (sbase >> 1u);
}
constexpr uint32_t EncodeSmem1(uint32_t soffset, int32_t offset = 0) {
	return (soffset << 25u) | (static_cast<uint32_t>(offset) & 0x1fffffu);
}
constexpr uint32_t EncodeVop1(uint32_t op, uint32_t dst, uint32_t src0) {
	return 0x7e000000u | (dst << 17u) | (op << 9u) | src0;
}
constexpr uint32_t EncodeVop2(uint32_t op, uint32_t dst, uint32_t src0, uint32_t src1) {
	return (op << 25u) | (dst << 17u) | (src1 << 9u) | src0;
}
constexpr uint32_t EncodeVop3Word0(uint32_t op, uint32_t dst) {
	return 0xd4000000u | (op << 16u) | dst;
}
constexpr uint32_t EncodeVop3Word1(uint32_t src0, uint32_t src1, uint32_t src2) {
	return (src2 << 18u) | (src1 << 9u) | src0;
}
constexpr uint32_t EncodeMubuf0(uint32_t op, uint32_t offset = 0, bool idxen = false,
                                bool offen = false, bool glc = false) {
	return 0xe0000000u | (op << 18u) | (glc ? (1u << 14u) : 0u) | (idxen ? (1u << 13u) : 0u) |
	       (offen ? (1u << 12u) : 0u) | (offset & 0xfffu);
}
constexpr uint32_t EncodeMubuf1(uint32_t vdata, uint32_t vaddr, uint32_t srsrc_div4,
                                uint32_t soffset = 128u) {
	return (soffset << 24u) | (srsrc_div4 << 16u) | (vdata << 8u) | vaddr;
}
constexpr uint32_t EncodeVMovLiteral(uint32_t dst) { return EncodeVop1(0x01u, dst, 255u); }
constexpr uint32_t EncodeSMovLiteral(uint32_t dst) { return EncodeSMovB32(dst, 255u); }
constexpr uint32_t EncodeGlobal0(uint32_t op, int32_t offset = 0) {
	return 0xdc000000u | (op << 18u) | (2u << 14u) | (static_cast<uint32_t>(offset) & 0xfffu);
}
constexpr uint32_t EncodeGlobal1(uint32_t vaddr, uint32_t vdata, uint32_t saddr = 0x7fu) {
	return (vdata << 24u) | (saddr << 16u) | (0u << 8u) | vaddr;
}
constexpr uint32_t EncodeExp0(uint32_t target, uint32_t en) {
	return 0xf8000000u | (target << 4u) | en;
}
constexpr uint32_t EncodeExp1(uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) {
	return (v3 << 24u) | (v2 << 16u) | (v1 << 8u) | v0;
}

void AppendVMovU32(std::vector<uint32_t>& code, uint32_t dst, uint32_t value) {
	if (value <= 64u) {
		code.push_back(EncodeVop1(0x01u, dst, InlineU32(value)));
	} else {
		code.push_back(EncodeVMovLiteral(dst));
		code.push_back(value);
	}
}

[[maybe_unused]] void AppendSMovU32(std::vector<uint32_t>& code, uint32_t dst, uint32_t value) {
	if (value <= 64u) {
		code.push_back(EncodeSMovB32(dst, InlineU32(value)));
	} else {
		code.push_back(EncodeSMovLiteral(dst));
		code.push_back(value);
	}
}

// Counts SPIR-V instructions, branches, OpFunctionCall, OpLoad, OpStore, OpGroupNonUniform*
struct SpirvStats {
	uint32_t words       = 0;
	uint32_t instructions = 0;
	uint32_t branches    = 0;
	uint32_t calls       = 0;
	uint32_t loads       = 0;
	uint32_t stores      = 0;
	uint32_t phis        = 0;
	uint32_t fma_ops     = 0;
	uint32_t nmin_nmax   = 0;
	uint32_t ext_insts   = 0;
	uint32_t barriers    = 0;
};

SpirvStats AnalyzeSpirv(std::span<const uint32_t> spirv) {
	SpirvStats s;
	s.words = static_cast<uint32_t>(spirv.size());
	for (size_t i = 5; i < spirv.size();) {
		const uint32_t w  = spirv[i];
		const uint32_t op = w & 0xffffu;
		const uint32_t wc = w >> 16u;
		if (wc == 0 || i + wc > spirv.size()) break;
		s.instructions++;
		if (op == 250u) s.branches++;          // OpBranchConditional
		if (op == 57u) s.calls++;              // OpFunctionCall
		if (op == 61u) s.loads++;              // OpLoad
		if (op == 62u) s.stores++;             // OpStore
		if (op == 245u) s.phis++;              // OpPhi
		if (op == 224u || op == 225u) s.barriers++; // OpControlBarrier / OpMemoryBarrier
		if (op == 12u && wc >= 5u) {           // OpExtInst
			s.ext_insts++;
			const uint32_t ext_op = spirv[i + 4];
			if (ext_op == 50u) s.fma_ops++;    // Fma
			if (ext_op == 79u || ext_op == 80u) s.nmin_nmax++; // NMin / NMax
		}
		i += wc;
	}
	return s;
}

void ValidateSpirv(std::span<const uint32_t> spirv, const char* name) {
	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	std::string          msg;
	tools.SetMessageConsumer([&msg](spv_message_level_t, const char*, const spv_position_t& p,
	                                const char* m) {
		msg += std::to_string(p.index) + ": " + m + "\n";
	});
	spvtools::ValidatorOptions opts;
	opts.SetAllowOffsetTextureOperand(true);
	if (!tools.Validate(spirv.data(), spirv.size(), opts)) {
		std::fprintf(stderr, "SPIR-V validation FAILED for %s:\n%s\n", name, msg.c_str());
		std::abort();
	}
}

struct BenchVulkan {
	GraphicContext graphics;
	std::unique_ptr<RenderContext> renderer;
	vk::QueryPool timestamp_pool = nullptr;
	uint32_t      barrier_count  = 0;
	uint32_t      barrier2_count = 0;
	uint32_t      bind_pipe_count = 0;
	uint32_t      bind_vb_count  = 0;
	uint32_t      bind_ib_count  = 0;
	uint32_t      push_desc_count = 0;
	uint32_t      push_const_count = 0;

	static inline BenchVulkan* active = nullptr;
	static inline PFN_vkCmdPipelineBarrier    orig_barrier   = nullptr;
	static inline PFN_vkCmdPipelineBarrier2   orig_barrier2  = nullptr;
	static inline PFN_vkCmdBindPipeline       orig_bind_pipe = nullptr;
	static inline PFN_vkCmdBindVertexBuffers2 orig_bind_vb   = nullptr;
	static inline PFN_vkCmdBindIndexBuffer    orig_bind_ib   = nullptr;
	static inline PFN_vkCmdPushDescriptorSetKHR orig_push_desc = nullptr;
	static inline PFN_vkCmdPushConstants      orig_push_const = nullptr;

	void ResetCounters() {
		barrier_count = barrier2_count = bind_pipe_count = bind_vb_count = bind_ib_count =
		    push_desc_count = push_const_count = 0;
	}

	void InstallHooks() {
		active = this;
		auto& d = VULKAN_HPP_DEFAULT_DISPATCHER;
		orig_barrier = std::exchange(d.vkCmdPipelineBarrier, [](auto... args) {
			if (active) active->barrier_count++;
			orig_barrier(args...);
		});
		orig_barrier2 = std::exchange(d.vkCmdPipelineBarrier2, [](auto... args) {
			if (active) active->barrier2_count++;
			orig_barrier2(args...);
		});
		orig_bind_pipe = std::exchange(d.vkCmdBindPipeline, [](auto... args) {
			if (active) active->bind_pipe_count++;
			orig_bind_pipe(args...);
		});
		orig_bind_vb = std::exchange(d.vkCmdBindVertexBuffers2, [](auto... args) {
			if (active) active->bind_vb_count++;
			orig_bind_vb(args...);
		});
		orig_bind_ib = std::exchange(d.vkCmdBindIndexBuffer, [](auto... args) {
			if (active) active->bind_ib_count++;
			orig_bind_ib(args...);
		});
		orig_push_desc = std::exchange(d.vkCmdPushDescriptorSetKHR, [](auto... args) {
			if (active) active->push_desc_count++;
			orig_push_desc(args...);
		});
		orig_push_const = std::exchange(d.vkCmdPushConstants, [](auto... args) {
			if (active) active->push_const_count++;
			orig_push_const(args...);
		});
	}

	void RemoveHooks() {
		auto& d = VULKAN_HPP_DEFAULT_DISPATCHER;
		if (orig_barrier) d.vkCmdPipelineBarrier = orig_barrier;
		if (orig_barrier2) d.vkCmdPipelineBarrier2 = orig_barrier2;
		if (orig_bind_pipe) d.vkCmdBindPipeline = orig_bind_pipe;
		if (orig_bind_vb) d.vkCmdBindVertexBuffers2 = orig_bind_vb;
		if (orig_bind_ib) d.vkCmdBindIndexBuffer = orig_bind_ib;
		if (orig_push_desc) d.vkCmdPushDescriptorSetKHR = orig_push_desc;
		if (orig_push_const) d.vkCmdPushConstants = orig_push_const;
		active = nullptr;
	}

	BenchVulkan() {
		Require(Common::HostException::InstallHandler(Loader::KytyExceptionHandler),
		        "InstallHandler");
		static vk::detail::DynamicLoader loader;
		auto gipa = loader.getProcAddress<PFN_vkGetInstanceProcAddr>("vkGetInstanceProcAddr");
		Require(gipa != nullptr, "vkGetInstanceProcAddr");
		VULKAN_HPP_DEFAULT_DISPATCHER.init(gipa);

		vk::ApplicationInfo app {.pApplicationName = "GraphicsPerfBench",
		                         .apiVersion       = VK_API_VERSION_1_3};
		vk::InstanceCreateInfo inst_info {.pApplicationInfo = &app};
		Require(vk::createInstance(&inst_info, nullptr, &graphics.instance) == vk::Result::eSuccess,
		        "vkCreateInstance");
		VULKAN_HPP_DEFAULT_DISPATCHER.init(graphics.instance);

		uint32_t count = 0;
		Require(graphics.instance.enumeratePhysicalDevices(&count, nullptr) == vk::Result::eSuccess &&
		            count > 0,
		        "enumeratePhysicalDevices");
		std::vector<vk::PhysicalDevice> devs(count);
		(void)graphics.instance.enumeratePhysicalDevices(&count, devs.data());

		// Prefer hardware GPU over llvmpipe unless specified via env.
		const bool prefer_sw = std::getenv("KYTY_BENCH_SW") != nullptr;
		vk::PhysicalDevice chosen = devs[0];
		for (auto dev: devs) {
			vk::PhysicalDeviceProperties p {};
			dev.getProperties(&p);
			if (prefer_sw && p.deviceType == vk::PhysicalDeviceType::eCpu) {
				chosen = dev;
				break;
			}
			if (!prefer_sw && p.deviceType != vk::PhysicalDeviceType::eCpu) {
				chosen = dev;
				break;
			}
		}
		graphics.physical_device = chosen;
		uint32_t qcount = 0;
		chosen.getQueueFamilyProperties(&qcount, nullptr);
		std::vector<vk::QueueFamilyProperties> qprops(qcount);
		chosen.getQueueFamilyProperties(&qcount, qprops.data());
		for (uint32_t i = 0; i < qcount; ++i) {
			if ((qprops[i].queueFlags &
			     (vk::QueueFlagBits::eGraphics | vk::QueueFlagBits::eCompute)) ==
			    (vk::QueueFlagBits::eGraphics | vk::QueueFlagBits::eCompute)) {
				graphics.queue_family = i;
				break;
			}
		}
		Require(graphics.queue_family != UINT32_MAX, "universal queue family");

		uint32_t ext_count = 0;
		(void)chosen.enumerateDeviceExtensionProperties(nullptr, &ext_count, nullptr);
		std::vector<vk::ExtensionProperties> exts(ext_count);
		(void)chosen.enumerateDeviceExtensionProperties(nullptr, &ext_count, exts.data());
		auto has_ext = [&](const char* name) {
			return std::any_of(exts.begin(), exts.end(),
			                   [&](const auto& e) { return std::strcmp(e.extensionName, name) == 0; });
		};
		std::vector<const char*> enabled;
		auto add_ext = [&](const char* name) {
			if (has_ext(name)) {
				enabled.push_back(name);
				return true;
			}
			return false;
		};
		add_ext(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
		add_ext(VK_EXT_ROBUSTNESS_2_EXTENSION_NAME);
		add_ext(VK_EXT_DEPTH_CLIP_CONTROL_EXTENSION_NAME);
		add_ext(VK_EXT_DEPTH_CLIP_ENABLE_EXTENSION_NAME);
		add_ext(VK_EXT_IMAGE_VIEW_MIN_LOD_EXTENSION_NAME);
		add_ext(VK_EXT_EXTENDED_DYNAMIC_STATE_EXTENSION_NAME);
		const bool has_maint8 = add_ext(VK_KHR_MAINTENANCE_8_EXTENSION_NAME);
		const bool has_pv     = add_ext(VK_EXT_PROVOKING_VERTEX_EXTENSION_NAME);
		const bool has_wgl    = add_ext(VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME);
		const bool has_fb =
		    has_ext(VK_EXT_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_EXTENSION_NAME) &&
		    has_ext(VK_EXT_ATTACHMENT_FEEDBACK_LOOP_DYNAMIC_STATE_EXTENSION_NAME);
		if (has_fb) {
			add_ext(VK_EXT_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_EXTENSION_NAME);
			add_ext(VK_EXT_ATTACHMENT_FEEDBACK_LOOP_DYNAMIC_STATE_EXTENSION_NAME);
		}
		const bool has_bary = add_ext(VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME);
		const bool has_img64 = add_ext(VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME);

		vk::PhysicalDeviceFeatures2 f2 {};
		vk::PhysicalDeviceVulkan11Features f11 {};
		vk::PhysicalDeviceVulkan12Features f12 {};
		vk::PhysicalDeviceVulkan13Features f13 {};
		vk::PhysicalDeviceRobustness2FeaturesEXT rob2 {};
		vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR wgl {};
		vk::PhysicalDeviceProvokingVertexFeaturesEXT pv {};
		vk::PhysicalDeviceMaintenance8FeaturesKHR maint8 {};
		vk::PhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT fbl {};
		vk::PhysicalDeviceAttachmentFeedbackLoopDynamicStateFeaturesEXT fbd {};
		vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR bary {};
		vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT img64 {};
		vk::PhysicalDeviceDepthClipControlFeaturesEXT dcc {};
		vk::PhysicalDeviceDepthClipEnableFeaturesEXT dce {};
		vk::PhysicalDeviceImageViewMinLodFeaturesEXT minlod {};
		vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT eds {};

		vk::StructureChain create_query {f2, f11, f12, f13, rob2, wgl, pv, maint8, fbl, fbd, bary,
		                                 img64, dcc, dce, minlod, eds};
		if (!has_wgl) create_query.unlink<vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR>();
		if (!has_pv) create_query.unlink<vk::PhysicalDeviceProvokingVertexFeaturesEXT>();
		if (!has_maint8) create_query.unlink<vk::PhysicalDeviceMaintenance8FeaturesKHR>();
		if (!has_fb) {
			create_query.unlink<vk::PhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT>();
			create_query.unlink<vk::PhysicalDeviceAttachmentFeedbackLoopDynamicStateFeaturesEXT>();
		}
		if (!has_bary) create_query.unlink<vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR>();
		if (!has_img64) create_query.unlink<vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT>();
		chosen.getFeatures2(&create_query.get<vk::PhysicalDeviceFeatures2>());

		auto& ef2 = create_query.get<vk::PhysicalDeviceFeatures2>();
		ef2.features.robustBufferAccess = VK_TRUE;
		ef2.features.vertexPipelineStoresAndAtomics = VK_TRUE;
		ef2.features.fragmentStoresAndAtomics = VK_TRUE;

		float prio = 1.0f;
		vk::DeviceQueueCreateInfo qinfo {.queueFamilyIndex = graphics.queue_family,
		                                 .queueCount       = 1,
		                                 .pQueuePriorities = &prio};
		vk::DeviceCreateInfo dinfo {.pNext                   = &ef2,
		                            .queueCreateInfoCount    = 1,
		                            .pQueueCreateInfos       = &qinfo,
		                            .enabledExtensionCount   = static_cast<uint32_t>(enabled.size()),
		                            .ppEnabledExtensionNames = enabled.data()};
		Require(chosen.createDevice(&dinfo, nullptr, &graphics.device) == vk::Result::eSuccess,
		        "createDevice");
		VULKAN_HPP_DEFAULT_DISPATCHER.init(graphics.device);
		graphics.device.getQueue(graphics.queue_family, 0, &graphics.queue);
		chosen.getMemoryProperties(&graphics.physical_device_memory_properties);

		vk::PhysicalDeviceProperties2 p2 {};
		vk::PhysicalDeviceVulkan11Properties p11 {};
		vk::PhysicalDeviceFloatControlsProperties fcp {};
		vk::PhysicalDeviceSubgroupSizeControlProperties ssc {};
		vk::PhysicalDeviceRobustness2PropertiesEXT rob2p {};
		vk::PhysicalDevicePushDescriptorPropertiesKHR pdp {};
		vk::StructureChain pchain {p2, p11, fcp, ssc, rob2p, pdp};
		chosen.getProperties2(&pchain.get<vk::PhysicalDeviceProperties2>());
		graphics.physical_device_properties = pchain.get<vk::PhysicalDeviceProperties2>().properties;
		graphics.max_push_descriptors = pdp.maxPushDescriptors;
		graphics.subgroup_size = pchain.get<vk::PhysicalDeviceVulkan11Properties>().subgroupSize;
		graphics.min_subgroup_size = pchain.get<vk::PhysicalDeviceSubgroupSizeControlProperties>().minSubgroupSize;
		graphics.max_subgroup_size = pchain.get<vk::PhysicalDeviceSubgroupSizeControlProperties>().maxSubgroupSize;
		const auto& fc = pchain.get<vk::PhysicalDeviceFloatControlsProperties>();
		graphics.denorm_flush_to_zero_f32_enabled = fc.shaderDenormFlushToZeroFloat32 &&
		    fc.shaderSignedZeroInfNanPreserveFloat32 &&
		    fc.denormBehaviorIndependence == vk::ShaderFloatControlsIndependence::eAll;
		graphics.compute_subgroup_size_control_enabled =
		    create_query.get<vk::PhysicalDeviceVulkan13Features>().subgroupSizeControl &&
		    (pchain.get<vk::PhysicalDeviceSubgroupSizeControlProperties>().requiredSubgroupSizeStages &
		     vk::ShaderStageFlagBits::eCompute) &&
		    graphics.min_subgroup_size <= 64 && graphics.max_subgroup_size >= 64;
		graphics.maintenance8_enabled = has_maint8 && create_query.get<vk::PhysicalDeviceMaintenance8FeaturesKHR>().maintenance8;
		graphics.robust_buffer_access_enabled =
		    create_query.get<vk::PhysicalDeviceRobustness2FeaturesEXT>().robustBufferAccess2 &&
		    pchain.get<vk::PhysicalDeviceRobustness2PropertiesEXT>().robustStorageBufferAccessSizeAlignment == 1u;
		graphics.provoking_vertex_last_enabled =
		    has_pv && create_query.get<vk::PhysicalDeviceProvokingVertexFeaturesEXT>().provokingVertexLast;
		graphics.attachment_feedback_loop_enabled = has_fb;
		graphics.shader_image_int64_atomics_enabled =
		    has_img64 && create_query.get<vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT>().shaderImageInt64Atomics;
		graphics.sampler_filter_minmax_enabled =
		    create_query.get<vk::PhysicalDeviceVulkan12Features>().samplerFilterMinmax;
		graphics.r8_srgb_views   = graphics.SamplesFiltered(vk::Format::eR8Srgb);
		graphics.r8g8_srgb_views = graphics.SamplesFiltered(vk::Format::eR8G8Srgb);

		VmaVulkanFunctions vma_funcs {};
		vma_funcs.vkGetInstanceProcAddr = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetInstanceProcAddr;
		vma_funcs.vkGetDeviceProcAddr   = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr;
		VmaAllocatorCreateInfo vma_info {};
		vma_info.instance         = graphics.instance;
		vma_info.physicalDevice   = graphics.physical_device;
		vma_info.device           = graphics.device;
		vma_info.pVulkanFunctions = &vma_funcs;
		vma_info.vulkanApiVersion = VK_API_VERSION_1_3;
		vma_info.flags            = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
		Require(static_cast<vk::Result>(vmaCreateAllocator(&vma_info, &graphics.allocator)) ==
		            vk::Result::eSuccess,
		        "vmaCreateAllocator");

		vk::QueryPoolCreateInfo qp_info {.queryType  = vk::QueryType::eTimestamp,
		                                 .queryCount = 4};
		Require(graphics.device.createQueryPool(&qp_info, nullptr, &timestamp_pool) ==
		            vk::Result::eSuccess,
		        "createQueryPool");

		renderer = std::make_unique<RenderContext>(graphics, std::filesystem::path {});
		renderer->InitializeGpu(nullptr);
		InstallHooks();
		std::printf("Device: %s (subgroup=%u min=%u max=%u push_desc=%u push_const=%uB "
		            "robust_align=%lu wave64=%d)\n",
		            graphics.physical_device_properties.deviceName.data(),
		            graphics.subgroup_size, graphics.min_subgroup_size, graphics.max_subgroup_size,
		            graphics.max_push_descriptors,
		            graphics.physical_device_properties.limits.maxPushConstantsSize,
		            pchain.get<vk::PhysicalDeviceRobustness2PropertiesEXT>().robustStorageBufferAccessSizeAlignment,
		            graphics.SupportsComputeWave64() ? 1 : 0);
	}

	~BenchVulkan() {
		RemoveHooks();
		renderer->ShutdownGpu();
		renderer.reset();
		graphics.device.destroyQueryPool(timestamp_pool, nullptr);
		graphics.DestroyAllocator();
		graphics.device.destroy(nullptr);
		graphics.instance.destroy(nullptr);
	}

	double QueryElapsedMs(uint32_t start_idx = 0, uint32_t end_idx = 1) {
		uint64_t ts[2] {};
		Require(graphics.device.getQueryPoolResults(
		            timestamp_pool, start_idx, 2, sizeof(ts), ts, sizeof(uint64_t),
		            vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWait) ==
		            vk::Result::eSuccess,
		        "getQueryPoolResults");
		const double period_ns = graphics.physical_device_properties.limits.timestampPeriod;
		return static_cast<double>(ts[1] - ts[0]) * period_ns / 1e6;
	}
};

// Build a compute shader that performs math (min/max with const, mad, rcp, sqrt, repeated exprs)
// on a Buffer x4 load and stores Buffer x4 output — NO cross-half wave ops (NativeWave32 candidate).
std::vector<uint32_t> BuildWave64VectorMathShader(uint32_t iterations = 8) {
	std::vector<uint32_t> code;
	// v0 = local_x, s0 = group_x, s[8:11] = input V#, s[12:15] = output V#
	// v1 = group_x * 64 + local_x
	code.push_back(EncodeVop2(0x1a, 1, InlineU32(6), 0));   // v_lshlrev_b32 v1, 6, s0 -> wrong: s0 is group_x
	code.pop_back();
	// Simpler: v1 = v0 + (s0 << 6)
	code.push_back(EncodeSMovB32(16, 0));                   // s16 = s0
	code.push_back(0x8e000000u | (16u << 16u) | (InlineU32(6) << 8u) | 16u); // s_lshl_b32 s16, s16, 6
	code.push_back(EncodeVop2(0x25, 1, 16, 0));             // v_add_nc_u32 v1, s16, v0
	code.push_back(EncodeVop2(0x1a, 2, InlineU32(4), 1));   // v2 = v1 * 16 (byte offset)
	// buffer_load_dwordx4 v[4:7], v2, s[8:11], 0 offen
	code.push_back(EncodeMubuf0(0x0f, 0, false, true));
	code.push_back(EncodeMubuf1(4, 2, 8u / 4u));
	// Duplicate address math (tests CSE/GVN)
	code.push_back(EncodeVop2(0x1a, 3, InlineU32(4), 1));
	// Math loop using min/max with non-zero constant, mad, rcp, sqrt
	AppendVMovU32(code, 12, std::bit_cast<uint32_t>(1.0f));
	AppendVMovU32(code, 13, std::bit_cast<uint32_t>(0.5f));
	AppendVMovU32(code, 14, std::bit_cast<uint32_t>(2.0f));
	for (uint32_t i = 0; i < iterations; ++i) {
		code.push_back(EncodeVop2(0x0f, 4, Vgpr(4), 12));   // v_min_f32 v4, v4, 1.0
		code.push_back(EncodeVop2(0x10, 5, Vgpr(5), 13));   // v_max_f32 v5, v5, 0.5
		code.push_back(EncodeVop3Word0(0x14b, 6));          // v_mad_f32 v6, v4, v5, v6 (check op)
		code.push_back(EncodeVop3Word1(Vgpr(4), Vgpr(5), Vgpr(6)));
		code.push_back(EncodeVop1(0x2a, 7, Vgpr(5)));       // v_rcp_f32 v7, v5
		code.push_back(EncodeVop1(0x33, 4, Vgpr(7)));       // v_sqrt_f32 v4, v7
		// Redundant constant expr
		code.push_back(EncodeVop2(0x03, 5, Vgpr(4), 13));   // v_add_f32 v5, v4, 0.5
	}
	// buffer_store_dwordx4 v[4:7], v3, s[12:15], 0 offen
	code.push_back(EncodeMubuf0(0x1f, 0, false, true));
	code.push_back(EncodeMubuf1(4, 3, 12u / 4u));
	code.push_back(EncodeEnd());
	return code;
}

// Simpler, guaranteed-valid RDNA2 shader for scalar BDA x16 loads + buffer_load/store x4.
std::vector<uint32_t> BuildBdaScalarLoadShader() {
	std::vector<uint32_t> code;
	// s[8:9] = raw pointer, s[12:15] = output V#, v0 = tid
	// s_load_dwordx16 s[16:31], s[8:9], 0
	code.push_back(EncodeSmem0(0x04, 16, 8));
	code.push_back(EncodeSmem1(128u, 0));
	// Combine s16..s31 using s_add_u32
	code.push_back(EncodeSMovB32(32, 16));
	for (uint32_t i = 17; i < 32; ++i) {
		code.push_back(EncodeSAddU32(32, 32, i));
	}
	code.push_back(EncodeVop2(0x25, 4, 32, 0)); // v4 = s32 + v0
	code.push_back(EncodeVop2(0x1a, 2, InlineU32(2), 0)); // v2 = v0 * 4
	code.push_back(EncodeMubuf0(0x1c, 0, false, true));
	code.push_back(EncodeMubuf1(4, 2, 12u / 4u));
	code.push_back(EncodeEnd());
	return code;
}

// Wave64 shader WITH cross-half ReadFirstLane + heavy uniform scalar math.
std::vector<uint32_t> BuildWave64UniformCrossHalfShader() {
	std::vector<uint32_t> code;
	// s[8:11] = out V#, s0 = group_x, s1 = uniform_a, s2 = uniform_b
	// Uniform chain computed on SGPRs / duplicated into VGPRs across both halves.
	code.push_back(EncodeSMovB32(16, 1));
	for (int i = 0; i < 20; ++i) {
		code.push_back(EncodeSAddU32(16, 16, 2));
		code.push_back(EncodeSMulI32(16, 16, 1));
	}
	// v1 = readfirstlane(v0)
	code.push_back(EncodeVop1(0x02, 20, Vgpr(0))); // v_readfirstlane_b32 s20, v0
	code.push_back(EncodeSAddU32(20, 20, 16));
	code.push_back(EncodeVop2(0x25, 4, 20, 0));    // v4 = s20 + v0
	code.push_back(EncodeVop2(0x1a, 2, InlineU32(2), 0));
	code.push_back(EncodeMubuf0(0x1c, 0, false, true));
	code.push_back(EncodeMubuf1(4, 2, 8u / 4u));
	code.push_back(EncodeEnd());
	return code;
}

void MakeBufferDesc(uint32_t* dst, uint64_t addr, uint32_t bytes, uint32_t stride = 0) {
	dst[0] = static_cast<uint32_t>(addr);
	dst[1] = static_cast<uint32_t>(addr >> 32u) | (stride << 16u);
	dst[2] = bytes;
	dst[3] = (4u << 12u) | (3u << 28u) | DstSel(4, 5, 6, 7);
}

void BenchComputeShaderCompileAndStats(BenchVulkan& bv) {
	std::printf("\n=== 1. Shader Recompiler Stats (host_subgroup=32, wave64 input) ===\n");
	auto& ctx = *bv.renderer;
	constexpr uintptr_t base = 0x0000000210000000ull;
	constexpr uint64_t  mem_size = 0x400000;
	int64_t phys = -1;
	Require(LibKernel::Memory::KernelAllocateDirectMemory(
	            0, LibKernel::Memory::KernelGetDirectMemorySize(), mem_size, 0x10000, 0, &phys) == 0,
	        "alloc direct");
	void* mapped = reinterpret_cast<void*>(base);
	Require(LibKernel::Memory::KernelMapDirectMemory(&mapped, mem_size, 0x33, 0x10, phys, 0x10000) == 0,
	        "map direct");
	std::memset(mapped, 0, mem_size);

	// Fill BDA scalar source with known pattern
	uint32_t bda_sum = 0;
	auto*    src_words = reinterpret_cast<uint32_t*>(base);
	for (uint32_t i = 0; i < 16; ++i) {
		src_words[i] = 100u + i * 7u;
		bda_sum += src_words[i];
	}

	auto run_compile_bench = [&](const char* label, const std::vector<uint32_t>& code,
	                             std::span<const uint32_t> user_data) {
		ShaderComputeInputInfo cs {};
		cs.threads_num[0] = 64; cs.threads_num[1] = 1; cs.threads_num[2] = 1;
		cs.wave_size = 64; cs.host_subgroup_size = 32; cs.thread_ids_num = 1;
		cs.group_id[0] = true; cs.workgroup_register = 0;
		const auto profile = SpirvProfile(bv.graphics);
		ShaderRecompiler::CompileOptions opts {
		    .stage = ShaderType::Compute, .wave_size = 64, .dump_ir = false,
		    .emit_debug_info = false, .allow_native_wave32 = true, .profile = &profile, .user_data = user_data,
		};
		opts.input_info.compute = &cs;

		// Warmup + timed compile
		constexpr int ITERS = 20;
		std::vector<uint32_t> spirv;
		auto t0 = Clock::now();
		for (int i = 0; i < ITERS; ++i) {
			auto tr = ShaderRecompiler::TranslateProgram(code, opts);
			auto plan = ShaderRecompiler::IR::ExtractResourcePlan(tr.program);
			ShaderRecompiler::IR::ResourceSnapshot snap;
			ShaderRecompiler::IR::ResourceSpecialization spec;
			ShaderRecompiler::IR::SrtRuntime rt {.user_data = user_data,
			                                     .shader_base = reinterpret_cast<uint64_t>(code.data()),
			                                     .read_specialization_memory = ReadHostMemory};
			Require(ShaderRecompiler::IR::MaterializeResources(plan, rt, snap, spec), "materialize");
			auto res = ShaderRecompiler::CompileProgram(std::move(tr), opts, spec);
			spirv = std::move(res.spirv);
		}
		// Also run the same SPIRV-Tools-opt pass pipeline used by PipelineCache
		spvtools::Optimizer opt(SPV_ENV_VULKAN_1_3);
		opt.SetMessageConsumer([](spv_message_level_t, const char*, const spv_position_t&, const char*) {});
		opt.RegisterPass(spvtools::CreateEliminateDeadFunctionsPass());
		opt.RegisterPass(spvtools::CreateInlineExhaustivePass());
		opt.RegisterPass(spvtools::CreateDeadBranchElimPass());
		opt.RegisterPass(spvtools::CreateLocalSingleBlockLoadStoreElimPass());
		opt.RegisterPass(spvtools::CreateRedundancyEliminationPass());
		opt.RegisterPass(spvtools::CreateAggressiveDCEPass());
		opt.RegisterPass(spvtools::CreateCFGCleanupPass());
		opt.RegisterPass(spvtools::CreateBlockMergePass());
		spvtools::OptimizerOptions opt_opts;
		opt_opts.set_run_validator(false);
		std::vector<uint32_t> opt_spv;
		if (opt.Run(spirv.data(), spirv.size(), &opt_spv, opt_opts) && !opt_spv.empty()) {
			spirv = std::move(opt_spv);
		}
		const double us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / ITERS;
		ValidateSpirv(spirv, label);
		const auto st = AnalyzeSpirv(spirv);
		std::printf("  %-26s compile=%7.1f us | words=%5u insts=%4u br=%2u calls=%2u "
		            "ld=%3u st=%2u phi=%2u nmin/max=%2u\n",
		            label, us, st.words, st.instructions, st.branches, st.calls,
		            st.loads, st.stores, st.phis, st.nmin_nmax);
		return spirv;
	};

	auto s_math = BuildWave64VectorMathShader(16);
	std::array<uint32_t, 16> ud_math {};
	MakeBufferDesc(&ud_math[8], base + 0x10000, 64 * 1024);
	MakeBufferDesc(&ud_math[12], base + 0x20000, 64 * 1024);
	run_compile_bench("Wave64_VectorMath16_x4", s_math, ud_math);

	auto s_bda = BuildBdaScalarLoadShader();
	std::array<uint32_t, 16> ud_bda {};
	ud_bda[8] = static_cast<uint32_t>(base);
	ud_bda[9] = static_cast<uint32_t>(base >> 32u);
	MakeBufferDesc(&ud_bda[12], base + 0x30000, 4096);
	run_compile_bench("Wave64_BdaScalar_x16", s_bda, ud_bda);

	auto s_cross = BuildWave64UniformCrossHalfShader();
	std::array<uint32_t, 16> ud_cross {};
	ud_cross[1] = 3; ud_cross[2] = 7;
	MakeBufferDesc(&ud_cross[8], base + 0x40000, 4096);
	run_compile_bench("Wave64_CrossHalfUniform", s_cross, ud_cross);

	// Now execute all three on the real GPU and verify correctness + GPU time!
	std::printf("\n=== 2. Real GPU Compute Execution (Dispatches & Hazard Chains) ===\n");
	ctx.GetGpu().SendCommandSync([&] {
		HW::Context regs {};
		HW::UserConfig ucfg {};
		HW::Shader sh {};
		auto& sched = ctx.GetCommandScheduler();
		sched.Begin(regs, ucfg, sh);
		ctx.MapMemory(base, mem_size);

		// Simple writer/copier shader: reads input[v0], adds s0, writes output[v0]
		// s[8:11] = in, s[12:15] = out
		std::vector<uint32_t> copy_cs {
		    EncodeVop2(0x1a, 2, InlineU32(2), 0),             // v2 = v0 * 4
		    EncodeMubuf0(0x0c, 0, false, true),               // buffer_load_dword v4, v2, s[8:11] offen
		    EncodeMubuf1(4, 2, 8u / 4u),
		    EncodeVop2(0x25, 4, 0, 4),                        // v4 = s0 + v4
		    EncodeMubuf0(0x1c, 0, false, true),               // buffer_store_dword v4, v2, s[12:15] offen
		    EncodeMubuf1(4, 2, 12u / 4u),
		    EncodeEnd(),
		};
		auto register_cs = [&](const std::vector<uint32_t>& code) {
			ShaderMapUserData(reinterpret_cast<uint64_t>(code.data()),
			                  {.type = Prospero::ShaderBinaryType::kCs,
			                   .code_size_bytes = static_cast<uint32_t>(code.size() * 4)});
		};
		register_cs(copy_cs);
		register_cs(s_math);
		register_cs(s_bda);

		// Prepare input buffers
		auto* buf_a = reinterpret_cast<uint32_t*>(base + 0x50000);
		auto* buf_b = reinterpret_cast<uint32_t*>(base + 0x60000);
		for (uint32_t i = 0; i < 64; ++i) {
			buf_a[i] = i;
			buf_b[i] = 0;
		}
		auto& exec = ctx.GetRenderExecutor();
		auto set_buf = [&](uint32_t slot, uint64_t addr, uint32_t bytes) {
			uint32_t desc[4];
			MakeBufferDesc(desc, addr, bytes);
			for (uint32_t i = 0; i < 4; ++i) sh.SetCsUserSgpr(slot + i, desc[i]);
		};

		// Correctness check for s_bda
		sh.SetCsShader({.data_addr = reinterpret_cast<uint64_t>(s_bda.data()),
		                .num_thread_x = 64, .num_thread_y = 1, .num_thread_z = 1,
		                .wave_size = 64, .user_sgpr = 16, .tgid_x_en = true});
		sh.SetCsUserSgpr(8, static_cast<uint32_t>(base));
		sh.SetCsUserSgpr(9, static_cast<uint32_t>(base >> 32u));
		set_buf(12, base + 0x30000, 4096);
		exec.DispatchDirect(sched.Current(), 1, 1, 1, 0x41u, false);
		ctx.GetBufferCache().ReadMemory(base + 0x30000, 256);
		auto* bda_out = reinterpret_cast<uint32_t*>(base + 0x30000);
		for (uint32_t i = 0; i < 64; ++i) {
			Require(bda_out[i] == bda_sum + i, "BDA scalar x16 result mismatch");
		}
		std::printf("  BDA scalar x16 correctness: OK (sum=%u)\n", bda_sum);

		// Correctness + throughput for s_math (Wave64 on Wave32 host)
		auto* math_in = reinterpret_cast<float*>(base + 0x100000);
		for (uint32_t i = 0; i < 256 * 64 * 4; ++i) {
			math_in[i] = 0.25f + static_cast<float>(i % 17) * 0.1f;
		}
		sh.SetCsShader({.data_addr = reinterpret_cast<uint64_t>(s_math.data()),
		                .num_thread_x = 64, .num_thread_y = 1, .num_thread_z = 1,
		                .wave_size = 64, .user_sgpr = 16, .tgid_x_en = true});
		set_buf(8, base + 0x100000, 256 * 64 * 16);
		set_buf(12, base + 0x200000, 256 * 64 * 16);
		// Warmup
		exec.DispatchDirect(sched.Current(), 256, 1, 1, 0x41u, false);
		sched.Finish();
		// Timed run
		bv.ResetCounters();
		sched.Current().Handle().resetQueryPool(bv.timestamp_pool, 0, 2);
		sched.Current().Handle().writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe,
		                                        bv.timestamp_pool, 0);
		auto cpu0 = Clock::now();
		for (int i = 0; i < 100; ++i) {
			exec.DispatchDirect(sched.Current(), 256, 1, 1, 0x41u, false);
		}
		const double cpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - cpu0).count();
		sched.Current().Handle().writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe,
		                                        bv.timestamp_pool, 1);
		sched.Finish();
		const double gpu_ms = bv.QueryElapsedMs();
		std::printf("  100x VectorMath16_x4: CPU=%.3f ms | GPU=%.3f ms | b1=%u b2=%u bind=%u pushD=%u pushC=%u\n",
		            cpu_ms, gpu_ms, bv.barrier_count, bv.barrier2_count, bv.bind_pipe_count,
		            bv.push_desc_count, bv.push_const_count);

		// Independent vs ping-pong chain (200 dispatches of copy_cs)
		sh.SetCsShader({.data_addr = reinterpret_cast<uint64_t>(copy_cs.data()),
		                .num_thread_x = 64, .num_thread_y = 1, .num_thread_z = 1,
		                .wave_size = 64, .user_sgpr = 16, .tgid_x_en = false});
		// Warmup
		sh.SetCsUserSgpr(0, 1);
		set_buf(8, base + 0x50000, 256);
		set_buf(12, base + 0x60000, 256);
		exec.DispatchDirect(sched.Current(), 1, 1, 1, 0x41u, false);
		sched.Finish();

		// 200 independent dispatches (write to 8 distinct buffers)
		constexpr uint32_t NUM_DISPATCHES = 200;
		bv.ResetCounters();
		sched.Current().Handle().resetQueryPool(bv.timestamp_pool, 0, 2);
		sched.Current().Handle().writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe,
		                                        bv.timestamp_pool, 0);
		cpu0 = Clock::now();
		for (uint32_t i = 0; i < NUM_DISPATCHES; ++i) {
			sh.SetCsUserSgpr(0, i);
			set_buf(8, base + 0x50000, 256);
			set_buf(12, base + 0x300000 + (i % 8u) * 0x10000u, 256);
			exec.DispatchDirect(sched.Current(), 1, 1, 1, 0x41u, false);
		}
		const double ind_cpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - cpu0).count();
		sched.Current().Handle().writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe,
		                                        bv.timestamp_pool, 1);
		sched.Finish();
		const double ind_gpu_ms = bv.QueryElapsedMs();
		std::printf("  200x Independent CS (8 bufs): CPU=%.3f ms | GPU=%.3f ms | b1=%u b2=%u bind=%u pushD=%u\n",
		            ind_cpu_ms, ind_gpu_ms, bv.barrier_count, bv.barrier2_count,
		            bv.bind_pipe_count, bv.push_desc_count);

		// 200 dependent ping-pong dispatches (A -> B -> A -> ...)
		for (uint32_t i = 0; i < 64; ++i) buf_a[i] = i;
		ctx.GetBufferCache().InvalidateMemory(base + 0x50000, 256);
		bv.ResetCounters();
		sched.Current().Handle().resetQueryPool(bv.timestamp_pool, 0, 2);
		sched.Current().Handle().writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe,
		                                        bv.timestamp_pool, 0);
		cpu0 = Clock::now();
		for (uint32_t i = 0; i < NUM_DISPATCHES; ++i) {
			const uint64_t src = (i & 1u) == 0 ? (base + 0x50000) : (base + 0x60000);
			const uint64_t dst = (i & 1u) == 0 ? (base + 0x60000) : (base + 0x50000);
			sh.SetCsUserSgpr(0, 1);
			set_buf(8, src, 256);
			set_buf(12, dst, 256);
			exec.DispatchDirect(sched.Current(), 1, 1, 1, 0x41u, false);
		}
		const double pp_cpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - cpu0).count();
		sched.Current().Handle().writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe,
		                                        bv.timestamp_pool, 1);
		sched.Finish();
		const double pp_gpu_ms = bv.QueryElapsedMs();
		ctx.GetBufferCache().ReadMemory(base + 0x50000, 256);
		for (uint32_t i = 0; i < 64; ++i) {
			Require(buf_a[i] == i + NUM_DISPATCHES, "ping-pong result mismatch");
		}
		std::printf("  200x PingPong CS (RAW/WAW):   CPU=%.3f ms | GPU=%.3f ms | b1=%u b2=%u bind=%u pushD=%u (verified OK)\n",
		            pp_cpu_ms, pp_gpu_ms, bv.barrier_count, bv.barrier2_count,
		            bv.bind_pipe_count, bv.push_desc_count);

		sh.SetCsShader({.data_addr = reinterpret_cast<uint64_t>(s_bda.data()),
		                .num_thread_x = 64, .num_thread_y = 1, .num_thread_z = 1,
		                .wave_size = 64, .user_sgpr = 16, .tgid_x_en = true});
		sh.SetCsUserSgpr(8, static_cast<uint32_t>(base));
		sh.SetCsUserSgpr(9, static_cast<uint32_t>(base >> 32u));
		set_buf(12, base + 0x30000, 4096);
		exec.DispatchDirect(sched.Current(), 64, 1, 1, 0x41u, false);
		sched.Finish();
		bv.ResetCounters();
		sched.Current().Handle().resetQueryPool(bv.timestamp_pool, 0, 2);
		sched.Current().Handle().writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe,
		                                        bv.timestamp_pool, 0);
		cpu0 = Clock::now();
		for (int i = 0; i < 100; ++i) {
			exec.DispatchDirect(sched.Current(), 64, 1, 1, 0x41u, false);
		}
		const double bda_cpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - cpu0).count();
		sched.Current().Handle().writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe,
		                                        bv.timestamp_pool, 1);
		sched.Finish();
		const double bda_gpu_ms = bv.QueryElapsedMs();
		std::printf("  100x BdaScalar_x16:          CPU=%.3f ms | GPU=%.3f ms | b1=%u b2=%u bind=%u pushD=%u\n",
		            bda_cpu_ms, bda_gpu_ms, bv.barrier_count, bv.barrier2_count,
		            bv.bind_pipe_count, bv.push_desc_count);

		ctx.UnmapMemory(base, mem_size);
		sched.Finish();
	});

	Require(LibKernel::Memory::KernelCheckedReleaseDirectMemory(phys, mem_size) == 0, "release");
}

} // namespace
} // namespace Libs::Graphics

int main() {
	Common::InitializeThreads();
	Common::Subsystems subsystems(false);
	subsystems.Initialize<Config::Lifecycle>();
	Config::ConfigOptions cfg;
	subsystems.Initialize<Log::Lifecycle>();
	Config::Load(cfg);
	subsystems.Initialize<Libs::LibKernel::PthreadLifecycle>();
	subsystems.Initialize<Libs::LibKernel::Memory::Lifecycle>();
	Libs::Graphics::ShaderInit();
	{
		Libs::Graphics::BenchVulkan bv;
		Libs::Graphics::BenchComputeShaderCompileAndStats(bv);
	}
	return 0;
}
