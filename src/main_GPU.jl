using Printf, JLD2, CUDA, Revise
using BenchmarkTools, Infiltrator
using StaticArrays, LinearAlgebra

GC.gc()
CUDA.reclaim()

# Params contains the struct for the parameters
if !isdefined(Main, :Params)
    include(string(pwd(), "/src/Params.jl"))
end
# include("Params.jl")
using .Params

if length(ARGS) < 1
	error("Select an input file using one of the two ways:\n   - srun julia --project=@. main_GPU.jl input_file.txt \n   - Base.ARGS = ['input_file.txt']; include('src/main_GPU.jl'). Note that Base.ARGS should be defined once \n")
end


"""
	This function is responsable to read the input file "input/input_testcase.txt", needed for any test case.
	Any line of "input/input_testcase.txt" correspond to a data, do not change the alignment of the equal (=)
	sign, otherwise the code produce an error.
"""
function read_input_file(input_file_path)
	skip_lines 		= [1, 2, 3, 4, 5, 6, 19, 20, 32, 33, 46, 47, 57]
	int_lines		= [48, 49, 51, 52, 53, 54, 55, 56]
	bool_lines		= [13, 14, 15, 16, 17, 18]
	string_lines	= [7, 8, 9, 10, 11, 12]
	# float_lines		= # all the others
	input_data 		= []
	open(input_file_path, "r") do file
		n = 0
		for ln ∈ eachline(file)
			n += 1
			if any(skip_lines .== n)
				continue
			elseif n ≥ skip_lines[end]
				break
			end
			ln = ln[27:end]
			if any(int_lines .== n)
				ln = parse(Int64, ln)
			elseif any(bool_lines .== n)
				ln = parse(Bool, ln) 
			elseif any(string_lines .== n)
				ln = string(ln)
			else
				ln = parse(Float64, ln)
			end

			push!(input_data, ln)
		end
	end

	data = Params.InputData(
		input_data[1],
		input_data[2],
		input_data[3],
		input_data[4],
		input_data[5],
		input_data[6],
		input_data[7],
		input_data[8],
		input_data[9],
		input_data[10],
		input_data[11],
		input_data[12],
		input_data[13],
		input_data[14],
		input_data[15],
		input_data[16],
		input_data[17],
		input_data[18],
		input_data[19],
		input_data[20],
		input_data[21],
		input_data[22],
		input_data[23],
		input_data[24],
		input_data[25],
		input_data[26],
		input_data[27],
		input_data[28],
		input_data[29],
		input_data[30],
		input_data[31],
		input_data[32],
		input_data[33],
		input_data[34],
		input_data[35],
		input_data[36],
		input_data[37],
		input_data[38],
		input_data[39],
		input_data[40],
		input_data[41],
		input_data[42],
		input_data[43],
		input_data[44]
	)

	return data
end

"""
	Main function of the DOT PC implementation. It presents two methods: the first only need the testcase specification,
	the second also the mesh resolution along only one of the two directions, assuming square domain and equispacially 
	distributed grid points. The second is only used when calling "call_circular_dambreak" or "call_conicaldune". To run
	standard simulation use the first method.
"""
@views function DOT2D_GPU(testcase; do_check = false, do_save = false)
	#=
	In this function the 2D SWE + Exner system is solved using DOT nnumerical
	scheme. The equations are written in terms of the state vector
	Q = (H, qx, qy, η), D = H - η, u = qx/D, v = qy/D
	Developed by Amedeo Repele, University of Trento
	amedeo.repele@studenti.unitn.it
	=#

	# Physical Parameters
	ρw			= data.water_density		# Sediment density
	ρs			= data.sediment_density		# Sediment density
	λp			= data.bed_porosity			# Bed porosity
	Ds 			= data.median_grain_size	# Median sediment grain size
	cfl 		= data.cfl					# Courant stability condition
	maxiter_t	= data.max_iters			# maximum time iterations

	# Derived physical parameters
	Δ = (ρs - ρw)/ρw						# reduced sediment density
		
	# precomputed factors
	sqrtgΔDscubeoverPorosity = sqrt(9.81 * Δ * Ds^3)/(1-λp)
	_ΔDs = 1.0/(Δ*Ds)

	output 		= IC(data)					# Set the IC according to the selected testcase (via input.txt)
	Qcpu		= output[1]					# State vector on host
	QL 			= output[2]					# Left constant state
	QR 			= output[3]					# right constant state
	timeout 	= output[4]					# final time for the simulation
	p 			= output[5]					# struct containing 

	# Copy Qcpu for final checks
	Qcpuinit = copy(Qcpu)					# Save the initial conditions

	# Performance scalars
	dx = p.xspacing;	_dx = 1.0 / dx; _2dx = 1.0 / (2*dx)
	dy = p.yspacing;	_dy = 1.0 / dy; _2dy = 1.0 / (2*dy)
	nx = p.xpoints
	ny = p.ypoints
	lx = p.xdimension
	ly = p.ydimension

	# preinitialize xc and yc with very light type, than re-build them only if needed
	xc = LinRange(dx / 2, lx - dx / 2, nx)
	yc = LinRange(dy / 2, ly - dy / 2, ny)

	# numerics
	threads = (data.threads_x, data.threads_y)								# selected threads per block (per dimension) use (16, 16) for running on deltares GPUs
	blocks = (cld(nx, threads[1]), cld(ny, threads[2]))
	
	# evaluate the necessary shared memory for x_flux!/y_flux!
	shmemX = (data.threads_x + 1) * data.threads_y * 4 * sizeof(Float64)	# Q, coalescent access
	shmemY = (data.threads_y + 1) * data.threads_x * 4 * sizeof(Float64)

	# launch parameters for BC
	idxmax = 2*(nx+ny) - 8
	threads_BC = 64; blocks_BC = cld(idxmax, threads_BC)

    # Parametri lancio riduzione
    threads_λ = 256                                    # DEVE essere potenza di 2
    blocks_λ  = min(cld(nx * ny, threads_λ), 512)     # cap empirico: oltre non scala
    shmem_λ   = 2 * threads_λ * sizeof(Float64)       # 4096 byte con threads_λ=256

	@printf("\nthreads = (%d, %d), blocks = (%d, %d) \ntimeout = %.1f \n", threads[1], threads[2], blocks[1], blocks[2], timeout)

	ngp = data.Gauss_Points							# number of gaussian points
	sgp, wgp = gaussian_points(ngp)					# define points and weights depending on ngp
	@printf("Selected Gauss points: %d \n", ngp)

	# Initialize maximum wave speeds
	max_λx, max_λy = 1.e-12, 1.e-12

	# GPU (CUDA) array initialization
	Q				= CuArray{Float64}(undef, nx, ny, 4)
	DLx 			= CUDA.zeros(Float64, nx - 1, ny, 4)	# numerical fluctuations
	DRx 			= CUDA.zeros(Float64, nx - 1, ny, 4)	# numerical fluctuations
	DLy 			= CUDA.zeros(Float64, nx, ny - 1, 4)	# numerical fluctuations
	DRy 			= CUDA.zeros(Float64, nx, ny - 1, 4)	# numerical fluctuations
	local_slopes 	= CUDA.zeros(Float64, nx, ny, 2)		# local slopes for friction term

	# transform Q to a CUDA array
	Q = CuArray(permutedims(Qcpu, (2,3,1)))		# [nx,ny,4]	# define Q from Qcpu

	# Steams definition:
	s_dt 		= CUDA.CuStream()
	s_x 		= CUDA.CuStream()
	s_y 		= CUDA.CuStream()
	s_series	= CUDA.CuStream()

	# Events definition
	e_dt		= CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING)
	e_x 		= CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING)
	e_y 		= CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING)
	e_physical	= CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING)

	# Scalari device per la riduzione fused (vettori 1×1)
    λx_dev = CUDA.fill(Float64(-Inf), 1)
    λy_dev = CUDA.fill(Float64(-Inf), 1)

	# Convergence phase
	if testcase == "Xconicaldune" || testcase == "Yconicaldune" # CONVERGENCE time loop
		# Redefine the parameters for the convergence phase (the only changes are the A coefficients)
		# To disable solid transport
		p = Params.myparameters(
			9.81,			# gravity
			cfl, 			# CFL
			0.0,		# A Grass (A*q^m)
			3, 				# m Grass
			0, 			# A Meyer-Peter & Muller
			1.5,			# m Meyer-Peter & Muller
			0.047, 			# Critical Shields parameter
			0.0,		# A Engelund-Hansen
			2.5, 			# m Engelund-Hansen
			0.01, 			# Median Grain Size
			ρw, 			# Water density
			ρs, 			# Sediment density
			Δ, 				# Reduced weight
			_ΔDs,						# precomputed value 
			sqrtgΔDscubeoverPorosity,	# precomputed value 
			data.Manning,		# Manning roughness coefficient
			0.45, 			# r empyrical coefficient ∈ [0.3, 0.6]
			lx,
			ly,
			dx,
			dy,
			nx,
			ny,
			1.0/9.0,
			1.0/54.0,
			1.0/3.0,
			sqrt(3.0)/2.0,
			7.0/3.0
		)

		Qold  		= CUDA.zeros(Float64, nx, ny, 4)		# initialize the Q at the previous time step
		conv_vec	= CUDA.zeros(Float64, nx, ny, 4)		# initialize vector of differences
		steady_tol	= 1.e-4									# tolerance for defining the steady state
		output_path = string(pwd(), "/", data.checkpoints_folder_IC)

		# CONVERGENCE time loop
		it = 1; dt = 0.0; time = 0.0									# initialize simulation
		nvis = data.nvis_convergence						# number of prints
		steadyflow_reached = false
				
		if data.do_save_checkpoints_IC
			output_file_path = string(output_path, "/$(testcase)_0.jld2")
			@save output_file_path Qcpu xc yc lx ly time
		end

		CUDA.@sync @cuda blocks=blocks threads=threads compute_local_slopes!(local_slopes, Q, _dx, _dy, _2dx, _2dy, p)
		t_tic = Base.time()
		@printf("\nCONVERGENCE time loop: \nConvergence tolerance = %.2e\n", steady_tol)
		while it ≤ maxiter_t && !steadyflow_reached
			# This part of the code is looking for the steady flowconditions to be
			# used as initial conditions for the real imulation.
			# So far the bed is considered FIXED!!

			# Launch heaviest kernels first
			CUDA.@sync @cuda blocks=blocks threads=threads shmem=shmemX x_flux!(DLx, DRx, Q, sgp, wgp, local_slopes, p, Val(4)) 	# evaluate numerical fluctuations
			CUDA.@sync @cuda blocks=blocks threads=threads shmem=shmemY y_flux!(DLy, DRy, Q, sgp, wgp, local_slopes, p, Val(4))		# evaluate numerical fluctuations

			# Compute maximum eigenvalues
			CUDA.@sync @cuda blocks=1 threads=1 reset_lambda!(λx_dev, λy_dev)
			CUDA.@sync @cuda blocks=blocks_λ threads=threads_λ shmem=shmem_λ compute_max_Λ!(λx_dev, λy_dev, Q, p)

			max_λx = max(1e-12, Array(λx_dev)[1])
			max_λy = max(1e-12, Array(λy_dev)[1])

			# compute Δt
			dt = cfl/(max_λx*_dx + max_λy*_dy) 	

			@assert !isnan(dt) "dt is NaN, simulation stopped at iteration $it \n"

			dtdx, dtdy = dt * _dx, dt * _dy		# Precompute constant factors

			CUDA.@sync @cuda blocks=blocks threads=threads mat_copy!(Qold, Q, p)
			CUDA.@sync @cuda blocks=blocks threads=threads update!(Q, DLx, DRx, DLy, DRy, dtdx, dtdy, p) 
			CUDA.@sync @cuda blocks=blocks_BC threads=threads_BC Boundary_conditions!(Q, QL, QR, p) 
			CUDA.@sync @cuda blocks=blocks threads=threads compute_local_slopes!(local_slopes, Q, _dx, _dy, _2dx, _2dy, p)

			# Check convergence and stop criteria
			CUDA.@sync @cuda blocks=blocks threads=threads conv_criteria!(conv_vec, Q, Qold, p)
			max_conv = CUDA.reduce(max, conv_vec)
			if (abs(max_conv) ≤ steady_tol)
				steadyflow_reached = true
				@printf("Initial steady flow reached after %d iterations \n", it)
			end

			if do_check && it % nvis == 0
				@printf("  iteration: %d, dt: %.5f, err: %.5f \n", it, dt, max_conv)
				if data.do_save_checkpoints_IC
					Qcpu = Array(Q)
					output_file_path = string(output_path, "/$(testcase)_$(it).jld2")
					@save output_file_path Qcpu xc yc lx ly time
				end
			end
			it += 1
		end
		t_toc = Base.time() - t_tic
		@printf("Elapsed time for initial steady flow search = %.3f s \nWith timeout around = %.2f s \n", t_toc, dt*it)
		
		if data.do_save_checkpoints_IC 
			output_file_path = string(output_path, "/$(testcase)_$(it).jld2")
			@save output_file_path Qcpu xc yc lx ly time
			@printf("Saving IC checkpoints in folder %s \n", data.checkpoints_folder_IC)
		end
		
		# Restore the original parameters
		p = Params.myparameters(
			9.81,						# gravity
			cfl, 						# CFL
			data.A_Grass,				# A Grass (A*q^m)
			3, 							# m Grass
			data.A_MeyerPeterMuller, 	# A Meyer-Peter & Muller
			1.5,						# n Meyer-Peter & Muller
			0.047, 						# Critical Shields parameter
			data.A_EngelundHansen,		# A Engelund-Hansen
			2.5, 						# m Engelund-Hansen
			0.01, 						# Median Grain Size
			ρw, 						# Water density
			ρs, 						# Sediment density
			Δ, 							# Reduced weight
			_ΔDs,						# precomputed value 
			sqrtgΔDscubeoverPorosity,	# precomputed value 
			data.Manning,				# Manning roughness coefficient
			0.45, 						# r empyrical coefficient ∈ [0.3, 0.6]
			lx,
			ly,
			dx,
			dy,
			nx,
			ny,
			1.0/9.0,
			1.0/54.0,
			1.0/3.0,
			sqrt(3.0)/2.0,
			7.0/3.0
		)
	end

	# Saving initial conditions
	time = 0.0
	if do_save
		Qcpu = Array(Q)
		@save data.output_file_IC Qcpu xc yc lx ly time
		@printf("IC saved in %s \n", data.output_file_IC)
	end
	
	if data.do_save_checkpoints
		output_path = string(pwd(), "/", data.checkpoints_folder)
		output_file_path = string(output_path, "/$(testcase)_0.jld2")
		@save output_file_path Qcpu xc yc lx ly time
		@printf("Saving checkpoints in folder %s \n", data.checkpoints_folder)
	end

	@printf("\nSIMULATION time loop NOSYNC: \n")
	nvis = data.nvis_simulation								# number of visualization per time iteration
	it = 1;	 dt = 0.0
	timeout_reached = false						# flag for ending conditions

	CUDA.@sync @cuda blocks=1 threads=1 reset_lambda!(λx_dev, λy_dev)   # init per it=1

	# Steams definition:
	s_dt 		= CUDA.CuStream()
	s_x 		= CUDA.CuStream()
	s_y 		= CUDA.CuStream()
	s_series	= CUDA.CuStream()

	# Events definition
	e_dt		= CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING)
	e_x 		= CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING)
	e_y 		= CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING)
	e_physical	= CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING)

	# Compute local slopes for correction on solid transport
	# the first is outside, because the others are at the very end of the code
	if data.include_local_slopes
		CUDA.@sync @cuda blocks=blocks threads=threads compute_local_slopes!(local_slopes, Q, _dx, _dy, _2dx, _2dy, p)
	end

	t_tic = Base.time()							# time measurement	
	while it <= maxiter_t && !timeout_reached	# TIME LOOP
		it > 1 && CUDA.wait(e_physical, s_x)
		it > 1 && CUDA.wait(e_physical, s_y)

		# Launch heaviest kernels first
		@cuda blocks=blocks threads=threads shmem=shmemX stream=s_x x_flux!(DLx, DRx, Q, sgp, wgp, local_slopes, p, Val(3)) 	# evaluate numerical fluctuations
		record(e_x, s_x)
		@cuda blocks=blocks threads=threads shmem=shmemY stream=s_y y_flux!(DLy, DRy, Q, sgp, wgp, local_slopes, p, Val(3))		# evaluate numerical fluctuations
		record(e_y, s_y)

		# --- Time step ---
		# Compute the time step based on the CFL condition	
		it > 1 && CUDA.wait(e_physical, s_dt)

		@cuda blocks=1 threads=1 stream=s_dt reset_lambda!(λx_dev, λy_dev)
		@cuda blocks=blocks_λ threads=threads_λ shmem=shmem_λ stream=s_dt compute_max_Λ_fused!(λx_dev, λy_dev, Q, p)
		record(e_dt, s_dt)

		synchronize(e_dt) 
		max_λx = max(1e-12, Array(λx_dev)[1])
		max_λy = max(1e-12, Array(λy_dev)[1])

		# Compute Δt
		dt = cfl/(max_λx*_dx + max_λy*_dy)

		# control ending conditions
		if time + dt > timeout
			dt = timeout - time
			timeout_reached = true
		end
		time += dt								# update time

		dtdx, dtdy = dt * _dx, dt * _dy			# Precompute constant factors

		CUDA.wait(e_x, s_series) 
		CUDA.wait(e_y, s_series)

		# --- Update Step --- 
		@cuda blocks=blocks threads=threads stream=s_series update!(Q, DLx, DRx, DLy, DRy, dtdx, dtdy, p) 
		
		if data.include_friction 	# ----- Source step ----- 
			@cuda blocks=blocks threads=threads stream=s_series source_step!(Q, dt, p) 
		end

		# Smart BC imposition 
		@cuda blocks=blocks_BC threads=threads_BC stream=s_series Boundary_conditions!(Q, QL, QR, p) 
		
		if data.include_local_slopes # Compute local slopes for correction on solid transport 
			@cuda blocks=blocks threads=threads stream=s_series compute_local_slopes!(local_slopes, Q, _dx, _dy, _2dx, _2dy, p) 
		end

		# Set fluctuation to zero 
		record(e_physical, s_series) 

		if do_check && it % nvis == 0
			@printf("  time=%.3f, dt=%.3f\n", time, dt)
			@assert !isnan(dt) "dt is NaN, simulation stopped at iteration $it \n"
		end
		if it % nvis == 0 && data.do_save_checkpoints
			Qcpu = Array(Q)
			output_file_path = string(output_path, "/$(testcase)_$(it).jld2")
			@save output_file_path Qcpu xc yc lx ly time
		end
		it += 1		
	end
	t_toc = Base.time() - t_tic
	@printf("Elapsed time = %.3f s \nFinal time = %.3f s \n", t_toc, time)
	CUDA.synchronize()

	# Saving
	Qcpu = Array(Q)	
	if data.do_save_checkpoints 
		output_file_path = string(output_path, "/$(testcase)_$(it).jld2")
		@save output_file_path Qcpu xc yc lx ly time
	end

	if do_save
		output_file = data.output_file			
		@save output_file Qcpu xc yc lx ly time
		@printf("Final configuration saved in %s \n", data.output_file)
	end

	# Deallocate vectors
	CUDA.unsafe_free!(Q)
	CUDA.unsafe_free!(local_slopes)
	CUDA.unsafe_free!(DLx)
	CUDA.unsafe_free!(DRx)
	CUDA.unsafe_free!(DLy)
	CUDA.unsafe_free!(DRy)
end

@views function DOT2D_GPU(testcase, mesh, output_file; do_check = false, do_save = false)
	#=
	In this function the 2D SWE + Exner system is solved using DOT nnumerical
	scheme. The equations are written in terms of the state vector
	Q = (H, qx, qy, η), D = H - η, u = qx/D, v = qy/D
	Developed by Amedeo Repele, University of Trento
	amedeo.repele@studenti.unitn.it
	=#

	# Physical Parameters
	ρw			= data.water_density		# Sediment density
	ρs			= data.sediment_density		# Sediment density
	λp			= data.bed_porosity			# Bed porosity
	Ds 			= data.median_grain_size	# Median sediment grain size
	cfl 		= data.cfl					# Courant stability condition
	maxiter_t	= data.max_iters			# maximum time iterations

	# Derived physical parameters
	Δ = (ρs - ρw)/ρw						# reduced sediment density
		
	# precomputed factors
	sqrtgΔDscubeoverPorosity = sqrt(9.81 * Δ * Ds^3)/(1-λp)
	_ΔDs = 1.0/(Δ*Ds)
	
	nx = ny = mesh
	output 		= IC(data, nx, ny)					# Set the IC according to the selected testcase (via input.txt)
	Qcpu		= output[1]					# State vector on host
	QL 			= output[2]					# Left constant state
	QR 			= output[3]					# right constant state
	timeout 	= output[4]					# final time for the simulation
	p 			= output[5]					# struct containing 
	
	# Copy Qcpu for final checks
	Qcpuinit = copy(Qcpu)					# Save the initial conditions

	# Performance scalars
	dx = p.xspacing;	_dx = 1.0 / dx; _2dx = 1.0 / (2*dx)
	dy = p.yspacing;	_dy = 1.0 / dy; _2dy = 1.0 / (2*dy)
	lx = p.xdimension
	ly = p.ydimension

	p = Params.myparameters(
		9.81,			# gravity
		cfl, 			# CFL
		0.0,		# A Grass (A*q^m)
		3, 				# m Grass
		0, 			# A Meyer-Peter & Muller
		1.5,			# m Meyer-Peter & Muller
		0.047, 			# Critical Shields parameter
		0.0,		# A Engelund-Hansen
		2.5, 			# m Engelund-Hansen
		0.01, 			# Median Grain Size
		ρw, 			# Water density
		ρs, 			# Sediment density
		Δ, 				# Reduced weight
		_ΔDs,						# precomputed value 
		sqrtgΔDscubeoverPorosity,	# precomputed value 
		data.Manning,		# Manning roughness coefficient
		0.45, 			# r empyrical coefficient ∈ [0.3, 0.6]
		lx,
		ly,
		dx,
		dy,
		nx,
		ny,
		1.0/9.0,
		1.0/54.0,
		1.0/3.0,
		sqrt(3.0)/2.0,
		7.0/3.0
	)

	# preinitialize xc and yc with very light type, than re-build them only if needed
	xc = LinRange(dx / 2, lx - dx / 2, nx)
	yc = LinRange(dy / 2, ly - dy / 2, ny)

	# numerics
	threads = (data.threads_x, data.threads_y)								# selected threads per block (per dimension) use (16, 16) for running on deltares GPUs
	blocks = (cld(nx, threads[1]), cld(ny, threads[2]))
	
	# evaluate the necessary shared memory for x_flux!/y_flux!
	shmemX = (data.threads_x + 1) * data.threads_y * 4 * sizeof(Float64)	# Q, coalescent access
	shmemY = (data.threads_y + 1) * data.threads_x * 4 * sizeof(Float64)

	# launch parameters for BC
	idxmax = 2*(nx+ny) - 8
	threads_BC = 64; blocks_BC = cld(idxmax, threads_BC)

    # Parametri lancio riduzione
    threads_λ = 256                                    # DEVE essere potenza di 2
    blocks_λ  = min(cld(nx * ny, threads_λ), 512)     # cap empirico: oltre non scala
    shmem_λ   = 2 * threads_λ * sizeof(Float64)       # 4096 byte con threads_λ=256

	@printf("\nmesh = (%d x %d) \nthreads = (%d, %d), blocks = (%d, %d) \ntimeout = %.1f \n", nx, ny, threads[1], threads[2], blocks[1], blocks[2], timeout)

	ngp = data.Gauss_Points							# number of gaussian points
	sgp, wgp = gaussian_points(ngp)					# define points and weights depending on ngp
	@printf("Selected Gauss points: %d \n", ngp)

	# Initialize maximum wave speeds
	max_λx, max_λy = 1.e-12, 1.e-12

	# GPU (CUDA) array initialization
	Q				= CuArray{Float64}(undef, nx, ny, 4)
	DLx 			= CUDA.zeros(Float64, nx - 1, ny, 4)	# numerical fluctuations
	DRx 			= CUDA.zeros(Float64, nx - 1, ny, 4)	# numerical fluctuations
	DLy 			= CUDA.zeros(Float64, nx, ny - 1, 4)	# numerical fluctuations
	DRy 			= CUDA.zeros(Float64, nx, ny - 1, 4)	# numerical fluctuations
	local_slopes 	= CUDA.zeros(Float64, nx, ny, 2)		# local slopes for friction term

	# transform Q to a CUDA array
	Q = CuArray(permutedims(Qcpu, (2,3,1)))		# [nx,ny,4]	# define Q from Qcpu

	# Steams definition:
	s_dt 		= CUDA.CuStream()
	s_x 		= CUDA.CuStream()
	s_y 		= CUDA.CuStream()
	s_series	= CUDA.CuStream()

	# Events definition
	e_dt		= CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING)
	e_x 		= CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING)
	e_y 		= CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING)
	e_physical	= CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING)

	# Scalari device per la riduzione fused (vettori 1×1)
    λx_dev = CUDA.fill(Float64(-Inf), 1)
    λy_dev = CUDA.fill(Float64(-Inf), 1)

	# Convergence phase
	if testcase == "Xconicaldune" || testcase == "Yconicaldune" # CONVERGENCE time loop
		# Redefine the parameters for the convergence phase (the only changes are the A coefficients)
		# To disable solid transport
		p = Params.myparameters(
			9.81,			# gravity
			cfl, 			# CFL
			0.0,		# A Grass (A*q^m)
			3, 				# m Grass
			0, 			# A Meyer-Peter & Muller
			1.5,			# m Meyer-Peter & Muller
			0.047, 			# Critical Shields parameter
			0.0,		# A Engelund-Hansen
			2.5, 			# m Engelund-Hansen
			0.01, 			# Median Grain Size
			ρw, 			# Water density
			ρs, 			# Sediment density
			Δ, 				# Reduced weight
			_ΔDs,						# precomputed value 
			sqrtgΔDscubeoverPorosity,	# precomputed value 
			data.Manning,		# Manning roughness coefficient
			0.45, 			# r empyrical coefficient ∈ [0.3, 0.6]
			lx,
			ly,
			dx,
			dy,
			nx,
			ny,
			1.0/9.0,
			1.0/54.0,
			1.0/3.0,
			sqrt(3.0)/2.0,
			7.0/3.0
		)
		@infiltrate false

		Qold  		= CUDA.zeros(Float64, nx, ny, 4)		# initialize the Q at the previous time step
		conv_vec	= CUDA.zeros(Float64, nx, ny, 4)		# initialize vector of differences
		steady_tol	= 1.e-4									# tolerance for defining the steady state
		output_path = string(pwd(), "/", data.checkpoints_folder_IC)

		# CONVERGENCE time loop
		it = 1; dt = 0.0; time = 0.0									# initialize simulation
		nvis = data.nvis_convergence						# number of prints
		steadyflow_reached = false
				
		if data.do_save_checkpoints_IC
			output_file_path = string(output_path, "/$(testcase)_0.jld2")
			@save output_file_path Qcpu xc yc lx ly time
		end

		CUDA.@sync @cuda blocks=blocks threads=threads compute_local_slopes!(local_slopes, Q, _dx, _dy, _2dx, _2dy, p)
		t_tic = Base.time()
		@printf("\nCONVERGENCE time loop: \nConvergence tolerance = %.2e\n", steady_tol)
		while it ≤ maxiter_t && !steadyflow_reached
			# while it ≤ maxiter_t && !timeout_reached
			# This part of the code is looking for the steady flowconditions to be
			# used as initial conditions for the real imulation.
			# So far the bed is considered FIXED!!
			# Also the code structure is obsolete, but this part of the code is very fast

			# Launch heaviest kernels first
			CUDA.@sync @cuda blocks=blocks threads=threads shmem=shmemX x_flux!(DLx, DRx, Q, sgp, wgp, local_slopes, p, Val(4)) 	# evaluate numerical fluctuations
			CUDA.@sync @cuda blocks=blocks threads=threads shmem=shmemY y_flux!(DLy, DRy, Q, sgp, wgp, local_slopes, p, Val(4))		# evaluate numerical fluctuations

			# Compute the time step based on the CFL condition
			CUDA.@sync @cuda blocks=1 threads=1 reset_lambda!(λx_dev, λy_dev)
			CUDA.@sync @cuda blocks=blocks_λ threads=threads_λ shmem=shmem_λ compute_max_Λ_fused!(λx_dev, λy_dev, Q, p)

			max_λx = max(1e-12, Array(λx_dev)[1])
			max_λy = max(1e-12, Array(λy_dev)[1])

			dt = cfl/(max_λx*_dx + max_λy*_dy) 	

			@assert !isnan(dt) "dt is NaN, simulation stopped at iteration $it \n"

			dtdx, dtdy = dt * _dx, dt * _dy		# Precompute constant factors

			CUDA.@sync @cuda blocks=blocks threads=threads mat_copy!(Qold, Q, p)
			CUDA.@sync @cuda blocks=blocks threads=threads update!(Q, DLx, DRx, DLy, DRy, dtdx, dtdy, p) 
			CUDA.@sync @cuda blocks=blocks_BC threads=threads_BC Boundary_conditions!(Q, QL, QR, p) 
			CUDA.@sync @cuda blocks=blocks threads=threads compute_local_slopes!(local_slopes, Q, _dx, _dy, _2dx, _2dy, p)

			# Check convergence and stop criteria
			CUDA.@sync @cuda blocks=blocks threads=threads conv_criteria!(conv_vec, Q, Qold, p)
			max_conv = CUDA.reduce(max, conv_vec)
			if (abs(max_conv) ≤ steady_tol)
				steadyflow_reached = true
				@printf("Initial steady flow reached after %d iterations \n", it)
			end

			if do_check && it % nvis == 0
				@printf("  iteration: %d, dt: %.5f, err: %.5f \n", it, dt, max_conv)
				if data.do_save_checkpoints_IC
					Qcpu = Array(Q)
					output_file_path = string(output_path, "/$(testcase)_$(it).jld2")
					@save output_file_path Qcpu xc yc lx ly time
				end
			end
			it += 1
		end
		t_toc = Base.time() - t_tic
		@printf("Elapsed time for initial steady flow search = %.3f s \nWith timeout around = %.2f s \n", t_toc, dt*it)
		
		if data.do_save_checkpoints_IC 
			output_file_path = string(output_path, "/$(testcase)_$(it).jld2")
			@save output_file_path Qcpu xc yc lx ly time
			@printf("Saving IC checkpoints in folder %s \n", data.checkpoints_folder_IC)
		end
		
		# Redefine the original parameters
		p = Params.myparameters(
			9.81,						# gravity
			cfl, 						# CFL
			data.A_Grass,				# A Grass (A*q^m)
			3, 							# m Grass
			data.A_MeyerPeterMuller, 	# A Meyer-Peter & Muller
			1.5,						# n Meyer-Peter & Muller
			0.047, 						# Critical Shields parameter
			data.A_EngelundHansen,		# A Engelund-Hansen
			2.5, 						# m Engelund-Hansen
			0.01, 						# Median Grain Size
			ρw, 						# Water density
			ρs, 						# Sediment density
			Δ, 							# Reduced weight
			_ΔDs,						# precomputed value 
			sqrtgΔDscubeoverPorosity,	# precomputed value 
			data.Manning,				# Manning roughness coefficient
			0.45, 						# r empyrical coefficient ∈ [0.3, 0.6]
			lx,
			ly,
			dx,
			dy,
			nx,
			ny,
			1.0/9.0,
			1.0/54.0,
			1.0/3.0,
			sqrt(3.0)/2.0,
			7.0/3.0
		)
	end
	# =#

	# Saving initial conditions
	time = 0.0
	if do_save
		Qcpu = Array(Q)
		@save data.output_file_IC Qcpu xc yc lx ly time
		@printf("IC saved in %s \n", data.output_file_IC)
	end
	
	if data.do_save_checkpoints
		output_path = string(pwd(), "/", data.checkpoints_folder)
		output_file_path = string(output_path, "/$(testcase)_0.jld2")
		@save output_file_path Qcpu xc yc lx ly time
		@printf("Saving checkpoints in folder %s \n", data.checkpoints_folder)
	end

	@printf("\nSIMULATION time loop NOSYNC: \n")
	nvis = data.nvis_simulation								# number of visualization per time iteration
	it = 1;	 dt = 0.0
	timeout_reached = false						# flag for ending conditions

	CUDA.@sync @cuda blocks=1 threads=1 reset_lambda!(λx_dev, λy_dev)   # init per it=1

	# Steams definition:
	s_dt 		= CUDA.CuStream()
	s_x 		= CUDA.CuStream()
	s_y 		= CUDA.CuStream()
	s_series	= CUDA.CuStream()

	# Events definition
	e_dt		= CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING)
	e_x 		= CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING)
	e_y 		= CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING)
	e_physical	= CUDA.CuEvent(CUDA.EVENT_DISABLE_TIMING)

	# Compute local slopes for correction on solid transport
	# the first is outside, because the others are at the very end of the code
	if data.include_local_slopes
		CUDA.@sync @cuda blocks=blocks threads=threads compute_local_slopes!(local_slopes, Q, _dx, _dy, _2dx, _2dy, p)
	end

	# Time measurement
	t_tic = Base.time()							# time measurement	
	while it <= maxiter_t && !timeout_reached	# TIME LOOP
		it > 1 && CUDA.wait(e_physical, s_x)
		it > 1 && CUDA.wait(e_physical, s_y)

		# Launch heaviest kernels first
		@cuda blocks=blocks threads=threads shmem=shmemX stream=s_x x_flux!(DLx, DRx, Q, sgp, wgp, local_slopes, p, Val(3)) 	# evaluate numerical fluctuations
		record(e_x, s_x)
		@cuda blocks=blocks threads=threads shmem=shmemY stream=s_y y_flux!(DLy, DRy, Q, sgp, wgp, local_slopes, p, Val(3))		# evaluate numerical fluctuations
		record(e_y, s_y)

		# --- Time step ---
		# Compute the time step based on the CFL condition	
		it > 1 && CUDA.wait(e_physical, s_dt)

		@cuda blocks=1 threads=1 stream=s_dt reset_lambda!(λx_dev, λy_dev)
		@cuda blocks=blocks_λ threads=threads_λ shmem=shmem_λ stream=s_dt compute_max_Λ_fused!(λx_dev, λy_dev, Q, p)
		record(e_dt, s_dt)

		synchronize(e_dt) 
		max_λx = max(1e-12, Array(λx_dev)[1])
		max_λy = max(1e-12, Array(λy_dev)[1])

		dt = cfl/(max_λx*_dx + max_λy*_dy) 		# calculate Δt with CFL condition

		# control ending conditions
		if time + dt > timeout
			dt = timeout - time
			timeout_reached = true
		end
		time += dt								# update time

		dtdx, dtdy = dt * _dx, dt * _dy			# Precompute constant factors

		CUDA.wait(e_x, s_series) 
		CUDA.wait(e_y, s_series)

		# --- Update Step --- 
		@cuda blocks=blocks threads=threads stream=s_series update!(Q, DLx, DRx, DLy, DRy, dtdx, dtdy, p) 
		
		if data.include_friction 	# ----- Source step ----- 
			@cuda blocks=blocks threads=threads stream=s_series source_step!(Q, dt, p) 
		end

		# Smart BC imposition 
		@cuda blocks=blocks_BC threads=threads_BC stream=s_series Boundary_conditions!(Q, QL, QR, p) 
		
		if data.include_local_slopes # Compute local slopes for correction on solid transport 
			@cuda blocks=blocks threads=threads stream=s_series compute_local_slopes!(local_slopes, Q, _dx, _dy, _2dx, _2dy, p) 
		end
		record(e_physical, s_series) 

		if do_check && it % nvis == 0
			@printf("  time=%.3f, dt=%.3f\n", time, dt)
			@assert !isnan(dt) "dt is NaN, simulation stopped at iteration $it \n"
		end
		if it % nvis == 0 && data.do_save_checkpoints
			Qcpu = Array(Q)
			output_file_path = string(output_path, "/$(testcase)_$(it).jld2")
			@save output_file_path Qcpu xc yc lx ly time
		end
		it += 1		
	end # =#
	t_toc = Base.time() - t_tic
	@printf("Elapsed time = %.3f s \nFinal time = %.3f s \n", t_toc, time)
	CUDA.synchronize()

	# Saving
	Qcpu = Array(Q)
	
	if data.do_save_checkpoints 
		output_file_path = string(output_path, "/$(testcase)_$(it).jld2")
		@save output_file_path Qcpu xc yc lx ly time
	end

	if do_save
		@save output_file Qcpu xc yc lx ly time
		@printf("Final configuration saved in %s \n", output_file)
	end

	# Deallocate vectors
	CUDA.unsafe_free!(Q)
	CUDA.unsafe_free!(local_slopes)
	CUDA.unsafe_free!(DLx)
	CUDA.unsafe_free!(DRx)
	CUDA.unsafe_free!(DLy)
	CUDA.unsafe_free!(DRy)
	return t_toc
end

"""
	Function responsable to initialize the simulation, reading the ARGS of the Julia call, setting up the boundary conditions
	to be used, as well as the transport closure.
"""
function initialization(input_file_path)
	data = read_input_file(input_file_path)

	# Call
	testcase_choice 	= data.testcase
	transport_closure 	= data.transport_closure

	@printf("Selected testcase: %s \n", testcase_choice)
	@printf("Using closure relationship: %s \n", transport_closure)	
	@printf("Output file: %s \n", data.output_file)
	@printf("IC output file: %s \n", data.output_file_IC)
	@printf("Initial n = %.3f \n", data.Manning)

	# Build paths for including external files
	num_fun_path   	= string(pwd(), "/src/numerical_fun_GPU.jl")
	phy_fun_path 	= string(pwd(), "/src/physical_fun_GPU.jl")
	closures_path	= string(pwd(), "/src/transport_closures/", transport_closure, "_closures_GPU.jl")

	# BC are threatted efficiently using same names and separated files
	# each, so that only the needed one is included, and any if condition
	# is avoided. 
	reflective_BC = false	
	reflective_cases = ("dambreak", "Xdambreak", "lakeatrest")
	if any(testcase_choice .== reflective_cases)
		reflective_BC = true
	end
	if reflective_BC
		BC_path	= string(pwd(), "/src/Boundary_conditions/reflective_BC_GPU.jl")
	else
		BC_path	= string(pwd(), "/src/Boundary_conditions/", testcase_choice, "_BC_GPU.jl")
	end
	return testcase_choice, num_fun_path, phy_fun_path, closures_path, BC_path, data
end

"""
	This function is calling the main DOT2D_GPU function many time using different mesh resultions (to be specified inside the 
	function itself) and related output file name with extesion .jld2. Originally written for the circular dambreak test case, 
	it may function for the other test case too.
"""
function call_circular_dambreak(testcase_choice, data)
	nx = [112, 224, 320, 704, 992]
	output = 	["output/dambreak_112pt.jld2",
				 "output/dambreak_224pt.jld2",
				 "output/dambreak_320pt.jld2",
				 "output/dambreak_704pt.jld2", 
				 "output/dambreak_992pt.jld2" 
	]
	sims = 1
	n_mesh = length(nx)
	times = zeros(Float64, sims, n_mesh)
	for mesh ∈ 1:n_mesh
		for i ∈ 1:sims
			@printf("\nmesh resolution %d \n", mesh)
			time = DOT2D_GPU(testcase_choice, nx[mesh], output[mesh]; do_check = data.do_checks, do_save = data.do_saves)
			times[i, mesh] = time
		end
	end
	@save "dambreak_execution_times.jld2" times
	return
end

"""
	This function is calling the main DOT2D_GPU function many time using different mesh resultions (to be specified inside the 
	function itself) and related output file name with extesion .jld2. Originally written for the conical dune evolution test case, 
	it may function for the other test case too.
"""
function call_conicaldune(testcase_choice, data)
	nx = [176, 256, 304, 352]
	output = 	["output/Xconicaldune_176pt.jld2",
				 "output/Xconicaldune_256pt.jld2",
				 "output/Xconicaldune_304pt.jld2",
				 "output/Xconicaldune_352pt.jld2"
	]
	sims = 1
	n_mesh = length(nx)
	times = zeros(Float64, sims, n_mesh)
	for mesh ∈ 1:n_mesh
		for i ∈ 1:sims
			@printf("\nmesh resolution %d \n", mesh)
			time = DOT2D_GPU(testcase_choice, nx[mesh], output[mesh]; do_check = data.do_checks, do_save = data.do_saves)
			times[i, mesh] = time
		end
	end
	@save "conicaldune_execution_times.jld2" times
	return nothing
end

initialization_set 	= initialization(Base.ARGS[1])
testcase_choice 	= initialization_set[1]
num_fun_path 		= initialization_set[2]
phy_fun_path 		= initialization_set[3] 
closures_path 		= initialization_set[4]
BC_path				= initialization_set[5]
data 				= initialization_set[6]
empty!(Base.ARGS)

include(num_fun_path)
include(phy_fun_path)
include(closures_path)
include(BC_path)


@printf("\nWarm-up...\n")

DOT2D_GPU(testcase_choice; do_check = data.do_checks, do_save = data.do_saves)

@printf("\nSelected simulation...\n")

DOT2D_GPU(testcase_choice; do_check = data.do_checks, do_save = data.do_saves)


# call_circular_dambreak(testcase_choice, data)

# call_conicaldune(testcase_choice, data)



