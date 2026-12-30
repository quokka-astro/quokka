// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#ifndef PARTICLE_STATIONARY_EVENT_HPP_
#define PARTICLE_STATIONARY_EVENT_HPP_

/// \file particle_stationary_event.hpp
/// \brief Prescribed, single-use events on a single 3D level.

#include "AMReX_GpuContainers.H"
#include "AMReX_ParallelDescriptor.H"
#include "particles/particle_types.hpp"

#include <array>
#include <cmath>
#include <set>
#include <utility>
#include <vector>

#if AMREX_SPACEDIM == 3
namespace quokka::stationary_event
{
using Container = StationaryEventParticleContainer;
using Particle = Container::ParticleType;
enum class Channel { SNIa, NSM };

/// CGS. The event ID is unique within its channel. The source ID identifies a separate mass budget.
struct Event {
	Channel channel;
	int id;
	int source;
	amrex::ParticleReal time;
	std::array<amrex::ParticleReal, 3> position;
	amrex::ParticleReal mass;
	amrex::ParticleReal thermalEnergy;
	std::array<amrex::ParticleReal, 3> velocity;

	[[nodiscard]] auto operator==(Event const &) const -> bool = default;
};

namespace detail
{
constexpr int channel = static_cast<int>(StationaryEventParticleIntIdx::channel);
constexpr int id = static_cast<int>(StationaryEventParticleIntIdx::event_id);
constexpr int source = static_cast<int>(StationaryEventParticleIntIdx::source_id);
constexpr int time = static_cast<int>(StationaryEventParticleRealIdx::event_time);
constexpr int mass = static_cast<int>(StationaryEventParticleRealIdx::ejecta_mass);
constexpr int energy = static_cast<int>(StationaryEventParticleRealIdx::thermal_energy);
constexpr int vx = static_cast<int>(StationaryEventParticleRealIdx::vx);

inline auto valid(Event const &e, amrex::Geometry const &geom) -> bool
{
	for (int d = 0; d < 3; ++d) {
		if (!std::isfinite(e.position[d]) || e.position[d] < geom.ProbLo(d) || e.position[d] >= geom.ProbHi(d) || !std::isfinite(e.velocity[d])) {
			return false;
		}
	}
	return (e.channel == Channel::SNIa || e.channel == Channel::NSM) && e.id >= 0 && e.source >= 0 && e.time > 0. && std::isfinite(e.time) && e.mass > 0. &&
	       std::isfinite(e.mass) && e.thermalEnergy >= 0. && std::isfinite(e.thermalEnergy);
}
} // namespace detail

/// Collective, fresh starts only. Only the I/O rank's list is read. Validate it before allocating IDs.
[[nodiscard]] inline auto seed(Container &pc, std::vector<Event> const &events) -> bool
{
	if (pc.finestLevel() != 0 || pc.TotalNumberOfParticles() != 0) {
		return false;
	}
	int valid = 1;
	if (amrex::ParallelDescriptor::IOProcessor()) {
		std::set<std::pair<Channel, int>> keys;
		for (auto const &e : events) {
			if (!detail::valid(e, pc.Geom(0)) || !keys.emplace(e.channel, e.id).second) {
				valid = 0;
				break;
			}
		}
	}
	amrex::ParallelDescriptor::Bcast(&valid, 1, amrex::ParallelDescriptor::IOProcessorNumber());
	if (valid == 0) {
		return false;
	}
	amrex::Vector<Particle> host;
	if (amrex::ParallelDescriptor::IOProcessor()) {
		host.reserve(events.size());
		for (auto const &e : events) {
			auto &p = host.emplace_back();
			p.id() = Particle::NextID();
			p.cpu() = amrex::ParallelDescriptor::MyProc();
			p.idata(detail::channel) = static_cast<int>(e.channel);
			p.idata(detail::id) = e.id;
			p.idata(detail::source) = e.source;
			p.rdata(detail::time) = e.time;
			p.rdata(detail::mass) = e.mass;
			p.rdata(detail::energy) = e.thermalEnergy;
			for (int d = 0; d < 3; ++d) {
				p.pos(d) = e.position[d];
				p.rdata(detail::vx + d) = e.velocity[d];
			}
		}
	}
	Container::AoS particles;
	particles.resize(host.size());
	amrex::Gpu::copy(amrex::Gpu::hostToDevice, host.begin(), host.end(), particles().begin());
	pc.AddParticlesAtLevel(particles, 0);
	return true;
}

/// Return only the events owned by this rank. Reading a batch leaves it available for a retry.
[[nodiscard]] inline auto localDue(Container const &pc, double end) -> std::vector<Event>
{
	AMREX_ALWAYS_ASSERT(pc.finestLevel() == 0 && std::isfinite(end));
	std::vector<Event> result;
	for (Container::ParConstIterType it(pc, 0); it.isValid(); ++it) {
		const auto &aos = it.GetArrayOfStructs();
		amrex::Vector<Particle> host(it.numParticles());
		amrex::Gpu::copy(amrex::Gpu::deviceToHost, aos.begin(), aos.begin() + it.numParticles(), host.begin());
		for (auto const &p : host) {
			if (p.id() > 0 && p.rdata(detail::time) <= end) {
				result.push_back({.channel = static_cast<Channel>(p.idata(detail::channel)),
						  .id = p.idata(detail::id),
						  .source = p.idata(detail::source),
						  .time = p.rdata(detail::time),
						  .position = {p.pos(0), p.pos(1), p.pos(2)},
						  .mass = p.rdata(detail::mass),
						  .thermalEnergy = p.rdata(detail::energy),
						  .velocity = {p.rdata(detail::vx), p.rdata(detail::vx + 1), p.rdata(detail::vx + 2)}});
			}
		}
	}
	return result;
}

/// Collective. Call with the same end time on all ranks only after the entire batch has been accepted.
inline void retire(Container &pc, double end)
{
	AMREX_ALWAYS_ASSERT(pc.finestLevel() == 0 && std::isfinite(end));
	for (Container::ParIterType it(pc, 0); it.isValid(); ++it) {
		auto *particles = it.GetArrayOfStructs()().data();
		amrex::ParallelFor(it.numParticles(), [=] AMREX_GPU_DEVICE(amrex::Long i) noexcept {
			auto &p = particles[i];
			if (p.rdata(detail::time) <= end) {
				p.id() = -1;
			}
		});
	}
	pc.Redistribute();
}
} // namespace quokka::stationary_event
#endif
#endif // PARTICLE_STATIONARY_EVENT_HPP_
