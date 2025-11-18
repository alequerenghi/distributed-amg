# OUTLINE

## 1. Preparation

Studied material connected to AMG for CFD:
- [text](../docs/Challenges_of_Scaling_Algebraic_Multigrid_Across_Modern_Multicore_Architectures.pdf) 
- [text](../docs/distributed_solver_sparse.pdf) 
- [text](../docs/Fasshauer2007_MeshfreeApproximationMethodsMATLAB.pdf) 
- [text](../docs/Fornberg2015_APrimerOnRadialBasisFunctionsApplicationsGeosciences.pdf) 
- [text](<../docs/Meshless Methods-2025-Vanka.pdf>) 
- [text](<../docs/PARALLEL ALGEBRAIC MULTIGRID METHODS.pdf>) 
- [text](<../docs/Parallelization of AMG.pdf>) 
- [text](../docs/subdomain_deflation_amg.pdf) 
- [text](../docs/Tesi_Polimi-22.pdf) 
- [text](../docs/TesiMiotti2023.pdf) 
- [text](../docs/TesiZamolo2018.pdf)
Studied material regarding Julia:
- Julia Basics
- Julia Multithreading
- Julia Distributed

## 2. Code Analisys

1. Look at the code
2. Understand the role of each portion
3. Start looking into the features

## 3. Julia Distributed

1. Get better understanding of Julia Distributed
2. Try with initial implementation using Distributed
3. Tested on local environment
4. Tested on docker using Master/Worker setup

## 4. BICGstab Rework

1. Look into BICGstab
2. Understand and solve problems with multithreading
3. New multithreaded implementation for AMG and BICGstab
3. Tested multithreaded BICGstab
4. Refactor

### 5. Distributed

1. New implementation from increased experience
2. Code refactor and multithreading implementation

## 6. MPI

1. First naive implementation: broadcast AMG and then go
2. Impossible to use with big matrices
3. New implementation: scatter a matrix each time
4. Precompute some values to reduce scatter times
5. Benchmark scatter techniques for vectors and matrices
5. Newest implementation: broadcast matrices and create AMG_level on each rank