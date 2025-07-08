include("../power_library/src/PowerMonitor.jl")
using .PowerMonitor
using Printf, CUDA

# Test CPU power monitoring
@PowerMonitor.monitor_power_block "cpu_power_data.csv" begin
    # Simulate some CPU work
    sum(rand(Float64, 10^6))
end

# Test GPU power monitoring
@PowerMonitor.monitor_power_block "gpu_power_data.csv" begin
    # Simulate some GPU work
    x = cu(rand(Float32, 10^6))
    y = x .^ 2
    sleep(4.0)
end
