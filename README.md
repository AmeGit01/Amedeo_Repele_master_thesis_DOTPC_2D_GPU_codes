# Amedeo_Repele_master_thesis_DOTPC_2D_GPU_codes
This repository contains documented and commented codes solving the system of equations composed by the 2D Shallow Water Equation coupled with the 2D Exner equation, implemented in Julia programming language, running on NVIDIA GPUs

### Before the first run
The main_GPU.jl file is set to perform the following simulations when run:
- Warmup simulation, using data specified in input .txt file;
- Simulation specified by the input .txt file.

## What to know 
The first simulation that start is always slower than actual speed because of the JIT compilation. From the second on, simulations runs at maximum speed. For this reason, a preliminary call to the same function must always be present.

To compile the code it is necessary to locate the folder into a machine (host) with CUDA driver installed and a GPU (device) available. The steps for running the model are:

Clone the Git repository:
	within the terminal, browse to the folder in which you want to save your local version of the repository, then run the command line:
		git clone https://github.com/AmeGit01/Amedeo_Repele_master_thesis_DOTPC_2D_GPU_codes.git

Ensure Julia is installed in your host by running the command line:
		julia --verison
	if no version are displayed, than follow https://julialang.org/downloads/

Open a terminal within VSCode, browse to the repository, than type the command lines

using REPL:
		julia
	the REPL opens, than
		]	
	than, within the package mode:
		activate .
		instantiate
	It could be necessary to run (update) after or instead of instantiate
	instantiate (or update) should be necessary only the first time.
	Then, after the processes are complete, exit the REPL typing Ctrl+D, and run the code typing:
		julia --project=@. src/main_GPU.jl input/input_testcase.txt

otherwise:
		julia --project=@. using Pkg; Pkg.instantiate(); src/main_GPU.jl input/input_testcase.txt 


All the specifics of the simulations have to be set within the input .txt files, located at input/ .
As reference, inside docs/ folder the complete and definitive version of the thesis.
