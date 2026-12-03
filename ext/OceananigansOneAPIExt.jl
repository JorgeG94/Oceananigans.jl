module OceananigansOneAPIExt

using Oceananigans: Oceananigans, CPU, GPU
using Oceananigans.DistributedComputations: DistributedComputations as DC
using Oceananigans.Utils: Utils
using oneAPI: oneAPI, oneArray

const ONEGPU = GPU{<:oneAPI.oneAPIBackend}
ONEGPU() = GPU(oneAPI.oneAPIBackend())

Oceananigans.Architectures.architecture(::oneArray) = ONEGPU()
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

DC.host_mapped_zeros(::ONEGPU, FT, dims...) = fill!(oneArray{FT, length(dims), oneAPI.oneL0.HostBuffer}(undef, dims...), zero(FT))

@inline Utils.sync_device!(::ONEGPU) = oneAPI.synchronize()
@inline Utils.sync_device!(::oneAPI.oneAPIBackend) = oneAPI.synchronize()

end # module
