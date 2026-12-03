module OceananigansOneAPIExt

using Oceananigans: Oceananigans, CPU, GPU
using Oceananigans.Grids: BoundaryTopology, Periodic
using Oceananigans.Solvers: Solvers
using AbstractFFTs: plan_fft!, plan_ifft!
using oneAPI: oneAPI, oneArray

const ONEGPU = GPU{<:oneAPI.oneAPIBackend}
ONEGPU() = GPU(oneAPI.oneAPIBackend())

Oceananigans.Architectures.architecture(::oneArray) = ONEGPU()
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

end # module
