# Julia Optimization Project

This project aims to optimize algorithm in Julia with different technologies.

## Timeline

| DATE   | TODO | DONE | COMMENTS 
|-----|------|------|----------|
| 22 May   | Finish implementation of my barrier     | Tried implementation of my barrier(not working in Julia)    |  N/A        |
| 23 May   | Read Parallel_MatrixVector_mult.pdf and Find a way to optimize residual function     | Investigating over MKLSparse.jl -> Valuable library to accelerate matrix-vector multiplication? No.  Moreover I investigate the Distributed library, offer a speedup in the AMG function of the serial of 200%, but does not see to scale up, further investigation neeeded.    |  Find out MKL was actually decreasing the perfomance        |
| 24 May   | Explore more the way Distributed library and @distributed macro works     | Distributed library discarded, thread continue to work better, @simd macro can suggest the compiler for single instruction multiple data, but does not really seems to work     | instead of using thread outside using them just inside the mul seems to work as well as the original threaded version         |
| 25 May | I just change the mul function obtaining the same results of threaded version, maybe using thread more internally can improve even more the runtime? | - | - |
| 26-30 May |  | I did manage to pin every single thread to a core improving the speed of the overall computation, I did that because from the profiler I observe that during loops every thread used to change core (because of the scheduler) | I should test this not on local machine but on a reserved one to be sure of the result|


## Multithreading 
Here are the profiling results for multithreading:

![Multithreading Profiling](/images/multithreading_profiling.png)

![Multithreading Zoom Profiling](/images/multithreading_zoom_profiling.png)

The final runtime of AMG is **47ms**.

## Single GPU

CUDA.has_cuda()
CUDA.version()
device = CUDA.device()
CUDA.name(device)
CUDA.memory_status()

## Multi GPU


## Getting Started

To get started with this project, follow these steps:

1. Clone the repository.
2. Install Julia.
3. Install the required packages.
4. Run the main script.


## License

This project is licensed under the [MIT License](LICENSE).
