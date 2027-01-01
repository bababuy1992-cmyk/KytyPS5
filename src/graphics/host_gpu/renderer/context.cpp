#include "common/assert.h"
#include "common/common.h"
#include "common/profiler.h"
#include "common/threads.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <algorithm>
#include <bit>
#include <cstring>
namespace Libs::Graphics {

CommandBuffer::CommandBuffer(CommandScheduler& scheduler)
    : m_context(scheduler.Context()), m_graphics(scheduler.Graphics()) {}

void CommandBuffer::Begin() {
	EXIT_IF(m_rendering || IsInvalid());
	auto buffer = Handle();

	vk::CommandBufferBeginInfo begin_info {};
	begin_info.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;

	auto result = buffer.begin(&begin_info);

	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);
	m_bound_graphics_pipeline    = nullptr;
	m_bound_compute_pipeline     = nullptr;
	m_bound_graphics_desc_set    = nullptr;
	m_bound_graphics_desc_layout = nullptr;
	m_bound_compute_desc_set     = nullptr;
	m_bound_compute_desc_layout  = nullptr;
	m_desc_cache_epoch           = UINT64_MAX;
	m_bound_index_buffer      = nullptr;
	m_bound_index_offset      = 0;
	m_bound_index_type        = vk::IndexType::eUint16;
	m_pending_write_count     = 0;
	m_pending_write_bloom     = 0;
	m_has_global_write_hazard = false;
	m_pending_write_stages    = {};
}

void CommandBuffer::BindPipeline(vk::PipelineBindPoint bind_point, vk::Pipeline pipeline) const {
	auto& cached = bind_point == vk::PipelineBindPoint::eCompute ? m_bound_compute_pipeline
	                                                             : m_bound_graphics_pipeline;
	if (cached == pipeline) {
		return;
	}
	cached = pipeline;
	Handle().bindPipeline(bind_point, pipeline);
}

void CommandBuffer::BindDescriptorSet(vk::PipelineBindPoint bind_point, vk::PipelineLayout layout,
                                      vk::DescriptorSet set) const {
	auto& cached_set = bind_point == vk::PipelineBindPoint::eCompute ? m_bound_compute_desc_set
	                                                                 : m_bound_graphics_desc_set;
	auto& cached_layout = bind_point == vk::PipelineBindPoint::eCompute
	                          ? m_bound_compute_desc_layout
	                          : m_bound_graphics_desc_layout;
	if (cached_set == set && cached_layout == layout) {
		return;
	}
	cached_set    = set;
	cached_layout = layout;
	Handle().bindDescriptorSets(bind_point, layout, 0, 1, &set, 0, nullptr);
}

void CommandBuffer::InvalidateBoundDescriptorSet(vk::PipelineBindPoint bind_point) const noexcept {
	if (bind_point == vk::PipelineBindPoint::eCompute) {
		m_bound_compute_desc_set    = nullptr;
		m_bound_compute_desc_layout = nullptr;
	} else {
		m_bound_graphics_desc_set    = nullptr;
		m_bound_graphics_desc_layout = nullptr;
	}
}

void CommandBuffer::InvalidateBoundState(vk::PipelineBindPoint bind_point) const noexcept {
	if (bind_point == vk::PipelineBindPoint::eCompute) {
		m_bound_compute_pipeline    = nullptr;
		m_bound_compute_desc_set    = nullptr;
		m_bound_compute_desc_layout = nullptr;
	} else {
		m_bound_graphics_pipeline    = nullptr;
		m_bound_graphics_desc_set    = nullptr;
		m_bound_graphics_desc_layout = nullptr;
	}
}

vk::DescriptorSet CommandBuffer::LookupCachedDescriptorSet(uint64_t hash,
                                                           vk::DescriptorSetLayout layout,
                                                           uint64_t pool_epoch) const noexcept {
	if (m_desc_cache_epoch != pool_epoch) {
		m_desc_set_cache.fill({});
		m_desc_cache_epoch = pool_epoch;
		return nullptr;
	}
	const auto& entry = m_desc_set_cache[hash & (m_desc_set_cache.size() - 1u)];
	if (entry.hash == hash && entry.layout == layout && entry.set != nullptr) {
		return entry.set;
	}
	return nullptr;
}

void CommandBuffer::StoreCachedDescriptorSet(uint64_t hash, vk::DescriptorSetLayout layout,
                                             vk::DescriptorSet set,
                                             uint64_t pool_epoch) const noexcept {
	if (m_desc_cache_epoch != pool_epoch) {
		m_desc_set_cache.fill({});
		m_desc_cache_epoch = pool_epoch;
	}
	m_desc_set_cache[hash & (m_desc_set_cache.size() - 1u)] = {hash, layout, set};
}

void CommandBuffer::BindIndexBuffer(vk::Buffer buffer, vk::DeviceSize offset,
                                    vk::IndexType type) const {
	if (m_bound_index_buffer == buffer && m_bound_index_offset == offset &&
	    m_bound_index_type == type) {
		return;
	}
	m_bound_index_buffer = buffer;
	m_bound_index_offset = offset;
	m_bound_index_type   = type;
	Handle().bindIndexBuffer(buffer, offset, type);
}

void CommandBuffer::ClearShaderWriteHazards() const {
	m_pending_write_count     = 0;
	m_pending_write_bloom     = 0;
	m_has_global_write_hazard = false;
	m_pending_write_stages    = {};
}

static uint64_t BufferBloomBit(vk::Buffer buffer) noexcept {
	const auto raw = reinterpret_cast<uint64_t>(static_cast<VkBuffer>(buffer));
	return uint64_t {1} << (((raw >> 6u) ^ (raw >> 12u)) & 63u);
}

void CommandBuffer::RecordComputeDispatch(std::span<const vk::DescriptorBufferInfo> read_buffers,
                                          std::span<const vk::Buffer> written_buffers,
                                          bool global_hazard,
                                          vk::PipelineStageFlags consumer_stages,
                                          bool needs_hazard_barrier_before,
                                          bool& emitted_barrier) const {
	emitted_barrier = false;
	const bool has_pending = m_pending_write_count != 0;
	bool conflict = m_has_global_write_hazard ||
	                ((global_hazard || needs_hazard_barrier_before) && has_pending);
	if (!conflict && has_pending) {
		const auto end = m_pending_write_buffers.data() + m_pending_write_count;
		for (const auto& info: read_buffers) {
			if (info.buffer == nullptr || (m_pending_write_bloom & BufferBloomBit(info.buffer)) == 0)
				continue;
			if (std::find(m_pending_write_buffers.data(), end, info.buffer) != end) {
				conflict = true;
				break;
			}
		}
		if (!conflict) {
			for (const auto buf: written_buffers) {
				if (buf == nullptr || (m_pending_write_bloom & BufferBloomBit(buf)) == 0) continue;
				if (std::find(m_pending_write_buffers.data(), end, buf) != end) {
					conflict = true;
					break;
				}
			}
		}
	}
	if (conflict && (m_pending_write_stages || m_has_global_write_hazard || needs_hazard_barrier_before)) {
		const auto src = m_pending_write_stages ? m_pending_write_stages
		                                        : vk::PipelineStageFlagBits::eAllCommands;
		const bool indirect =
		    static_cast<bool>(consumer_stages & vk::PipelineStageFlagBits::eDrawIndirect);
		const vk::AccessFlags dst_access =
		    vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite |
		    (indirect ? vk::AccessFlagBits::eIndirectCommandRead : vk::AccessFlags {});
		const vk::MemoryBarrier barrier {
		    .srcAccessMask = m_has_global_write_hazard || !m_pending_write_stages
		                         ? (vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite)
		                         : vk::AccessFlagBits::eShaderWrite,
		    .dstAccessMask = dst_access};
		Handle().pipelineBarrier(src, consumer_stages, vk::DependencyFlags {}, 1, &barrier, 0,
		                         nullptr, 0, nullptr);
		ClearShaderWriteHazards();
		emitted_barrier = true;
	}
	if (global_hazard) {
		m_has_global_write_hazard = true;
		m_pending_write_stages |= consumer_stages;
	} else if (!written_buffers.empty()) {
		for (const auto buf: written_buffers) {
			if (buf == nullptr) continue;
			const auto bit = BufferBloomBit(buf);
			const auto end = m_pending_write_buffers.data() + m_pending_write_count;
			if ((m_pending_write_bloom & bit) != 0 &&
			    std::find(m_pending_write_buffers.data(), end, buf) != end) {
				continue;
			}
			if (m_pending_write_count < m_pending_write_buffers.size()) {
				m_pending_write_buffers[m_pending_write_count++] = buf;
				m_pending_write_bloom |= bit;
			} else {
				m_has_global_write_hazard = true;
				break;
			}
		}
		m_pending_write_stages |= consumer_stages;
	}
}

void CommandBuffer::End() const {
	EndRendering();
	auto buffer = Handle();

	auto result = buffer.end();

	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);
}

void CommandBuffer::BeginRendering(const RenderState& state) const {
	if (m_rendering && m_render_state == state) {
		return;
	}
	EndRendering();

	std::array<vk::RenderingAttachmentInfo, RENDER_COLOR_ATTACHMENTS_MAX> colors {};
	for (uint32_t i = 0; i < state.num_color_attachments; i++) {
		const auto& attachment = state.color_attachments[i];
		colors[i].imageView    = attachment.image_view;
		colors[i].imageLayout  = attachment.image_layout;
		colors[i].loadOp       = vk::AttachmentLoadOp::eLoad;
		colors[i].storeOp      = vk::AttachmentStoreOp::eStore;
	}

	const auto&                 depth_stencil = state.depth_stencil_attachment;
	vk::RenderingAttachmentInfo depth {};
	depth.imageView   = depth_stencil.image_view;
	depth.imageLayout = depth_stencil.image_layout;
	depth.loadOp =
	    depth_stencil.depth_clear ? vk::AttachmentLoadOp::eClear : vk::AttachmentLoadOp::eLoad;
	depth.storeOp                       = vk::AttachmentStoreOp::eStore;
	depth.clearValue.depthStencil.depth = std::bit_cast<float>(depth_stencil.clear_value[0]);

	vk::RenderingAttachmentInfo stencil {};
	stencil.imageView   = depth_stencil.image_view;
	stencil.imageLayout = depth_stencil.image_layout;
	stencil.loadOp =
	    depth_stencil.stencil_clear ? vk::AttachmentLoadOp::eClear : vk::AttachmentLoadOp::eLoad;
	stencil.storeOp                         = vk::AttachmentStoreOp::eStore;
	stencil.clearValue.depthStencil.stencil = depth_stencil.clear_value[1];

	vk::RenderingInfo rendering {};
	rendering.renderArea.extent    = vk::Extent2D {state.width, state.height};
	rendering.layerCount           = state.num_layers;
	rendering.colorAttachmentCount = state.num_color_attachments;
	rendering.pColorAttachments    = colors.data();
	rendering.pDepthAttachment     = depth_stencil.has_depth ? &depth : nullptr;
	rendering.pStencilAttachment   = depth_stencil.has_stencil ? &stencil : nullptr;
	Handle().beginRendering(rendering);
	m_render_state = state;
	// The open pass holds the cleared contents, so a later clear begins a new pass.
	m_render_state.depth_stencil_attachment.depth_clear   = false;
	m_render_state.depth_stencil_attachment.stencil_clear = false;
	m_rendering                                           = true;
}

void CommandBuffer::EndRendering() const {
	if (!m_rendering) {
		return;
	}
	Handle().endRendering();
	m_rendering = false;
}

} // namespace Libs::Graphics
