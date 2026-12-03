module OceananigansOneAPIExt

using Oceananigans: Oceananigans, CPU, GPU
using Oceananigans.DistributedComputations: DistributedComputations
using Oceananigans.Grids: BoundaryTopology, Periodic
using Oceananigans.Solvers: Solvers
using Oceananigans.Utils: Utils
using AbstractFFTs: plan_fft!, plan_ifft!
using oneAPI: oneAPI, oneArray

const ONEGPU = GPU{<:oneAPI.oneAPIBackend}
ONEGPU() = GPU(oneAPI.oneAPIBackend())

Oceananigans.Architectures.architecture(::oneArray) = ONEGPU()
Oceananigans.Architectures.architecture(::Type{oneArray}) = ONEGPU()
Oceananigans.Architectures.array_type(::ONEGPU) = oneArray
Oceananigans.Architectures.device!(::ONEGPU, i) = oneAPI.device!(i + 1)
Base.summary(::ONEGPU) = "ONEGPU"

Oceananigans.Architectures.on_architecture(::ONEGPU, a::Number) = a
Oceananigans.Architectures.on_architecture(::ONEGPU, a::Array) = oneArray(a)
Oceananigans.Architectures.on_architecture(::ONEGPU, a::BitArray) = oneArray(a)
Oceananigans.Architectures.on_architecture(::CPU,    a::oneArray) = Array(a)
Oceananigans.Architectures.on_architecture(::ONEGPU, a::oneArray) = a
Oceananigans.Architectures.on_architecture(::ONEGPU, a::StepRangeLen) = a

@inline Oceananigans.Architectures.convert_to_device(::ONEGPU, args) = oneAPI.kernel_convert(args)
@inline Oceananigans.Architectures.convert_to_device(::ONEGPU, args::Tuple) = map(oneAPI.kernel_convert, args)

function Solvers.plan_forward_transform(A::oneArray, ::Union{BoundaryTopology, Periodic}, dims, planner_flag)
    length(dims) == 0 && return nothing
    return plan_fft!(A, dims)
end

function Solvers.plan_backward_transform(A::oneArray, ::Union{BoundaryTopology, Periodic}, dims, planner_flag)
    length(dims) == 0 && return nothing
    return plan_ifft!(A, dims)
end

DistributedComputations.host_mapped_zeros(::ONEGPU, FT, dims...) =
    fill!(oneArray{FT, length(dims), oneAPI.oneL0.HostBuffer}(undef, dims...), zero(FT))

# Without an event, `record_event!` falls back to synchronizing the device after every halo pack.
# Like a CUDA event, `event_done` reports on the latest record only: re-arming one Level Zero event on the device
# would leave it signaled from the previous record until the GPU reaches the reset, so each record takes the next
# event of a ring and resets it on the host, which only waits on a record that is long done.
mutable struct PackEvent
    pool :: oneAPI.oneL0.ZeEventPool
    events :: Vector{oneAPI.oneL0.ZeEvent}
    current :: Int
end

const pack_event_ring = 8

function DistributedComputations.new_event(::ONEGPU)
    L0 = oneAPI.oneL0
    pool = L0.ZeEventPool(oneAPI.context(), pack_event_ring, oneAPI.device(); flags = L0.ZE_EVENT_POOL_FLAG_HOST_VISIBLE)
    events = [L0.ZeEvent(pool, n; signal = L0.ZE_EVENT_SCOPE_FLAG_HOST, wait = L0.ZE_EVENT_SCOPE_FLAG_HOST) for n in 1:pack_event_ring]
    foreach(L0.signal, events)
    return PackEvent(pool, events, 1)
end

function DistributedComputations.record_event!(event::PackEvent, ::ONEGPU)
    next = mod1(event.current + 1, pack_event_ring)
    zevent = event.events[next]
    wait(zevent)
    reset(zevent)
    stream = oneAPI.global_stream(oneAPI.context(), oneAPI.device())
    oneAPI.oneL0.execute!(list -> oneAPI.oneL0.append_signal!(list, zevent), stream)
    event.current = next
    return nothing
end

DistributedComputations.event_done(event::PackEvent) = Base.isdone(event.events[event.current])

@inline Utils.sync_device!(::ONEGPU) = oneAPI.synchronize()
@inline Utils.sync_device!(::oneAPI.oneAPIBackend) = oneAPI.synchronize()

end # module
