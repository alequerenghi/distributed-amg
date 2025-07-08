using Test
include("PowerMonitor.jl")
import PowerMonitor
using .PowerMonitor
import PowerMonitor: @monitor_power_block
# Helper function to check if NVML is available before running GPU tests
function nvml_available()
    try
        return CUDA.has_nvml()
    catch
        return false
    end
end

@testset "PowerMonitor Library Tests" begin

    @testset "PowerData Structure" begin
        data = PowerMonitor.PowerData([0.1, 0.2], [50.0, 52.0], [10.0, 12.0])
        @test length(data.time) == 2
        @test length(data.gpu_power) == 2
        @test length(data.cpu_power) == 2
        @test data.gpu_power[1] == 50.0
    end

    @testset "CPUPowerMonitor Initialization" begin
        cpu_monitor = PowerMonitor.CPUPowerMonitor()
        @test cpu_monitor.prev_energy == 0.0
        @test cpu_monitor.prev_time == 0.0
        @test cpu_monitor.initialized == false
    end

    @testset "GPU Monitor Initialization" begin
        if nvml_available()
            @test_nowarn PowerMonitor.init_gpu_monitor()
        else
            @test_throws ErrorException PowerMonitor.init_gpu_monitor()
        end
    end

    @testset "Read CPU Power" begin
        cpu_monitor = PowerMonitor.CPUPowerMonitor()
        try
            power = PowerMonitor.read_cpu_power(cpu_monitor)
            @test power >= 0  # Power should be non-negative
        catch e
            @warn "Skipping CPU power test: $(e)"
        end
    end

    @testset "Monitor Power Function" begin
        if nvml_available()
            power_data = PowerMonitor.monitor_power(0.5, 0.1)
            @test length(power_data.time) > 0
            @test length(power_data.gpu_power) > 0
            @test length(power_data.cpu_power) > 0
        else
            @warn "Skipping monitor_power test due to missing NVML."
        end
    end

    @testset "Logging Power Data" begin
        file_name = "test_power_data.csv"
        data = PowerMonitor.PowerData([0.1, 0.2], [50.0, 52.0], [10.0, 12.0])
        PowerMonitor.log_power_data(file_name, data)

        # Check if file exists
        @test isfile(file_name)

        # Check content format
        lines = readlines(file_name)
        @test length(lines) > 1  # Ensure data is written
        @test occursin("Time(s),GPU_Power(W),CPU_Power(W)", lines[1])  # Header check

        # Clean up
        rm(file_name)
    end

    @testset "Monitor Power Block Macro" begin
        file_name = "test_power_block.csv"

        if nvml_available()
            @monitor_power_block file_name begin
                for _ in 1:10000
                    sqrt(rand())  # Simple workload
                end
            end

            # Check if power data file was generated
            @test isfile(file_name)

            # Read and validate contents
            lines = readlines(file_name)
            @test length(lines) > 1  # Ensure some data is written
            @test occursin("Time(s),GPU_Power(W),CPU_Power(W)", lines[1])  # Header check

            # Clean up
            rm(file_name)
        else
            @warn "Skipping monitor_power_block test due to missing NVML."
        end
    end

end
