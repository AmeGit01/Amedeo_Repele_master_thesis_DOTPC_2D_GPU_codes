@views function plot_results(xc, yc, Q::Array{Float64, 3}, lx, ly, time; slice_angle = 45, do_save = false)
	nx = length(xc)
    ny = length(yc)
	
	# Compute velocity magnitude
	H = Q[1, :, :]
	η = Q[4, :, :]
	D = @. H - η
	u = @. Q[2, :, :] / D
	v = @. Q[3, :, :] / D
    vel = sqrt.(u.^2 .+ v.^2)
    xll = Int64(ceil(3*nx/8))
	xlr = Int64(ceil(nx*(1-3/8)))
	yll = Int64(ceil(3*ny/8))
	ylr = Int64(ceil(nx*(1-3/8)))
    
    # Create heatmaps for h, u, v and vel
    p1 = heatmap(xc[xll:xlr], yc[yll:ylr], D'[xll:xlr, yll:ylr], 
				 title="Water Depth D", xlabel="x", ylabel="y", 
				 aspect_ratio=1)
    p2 = heatmap(xc[xll:xlr], yc[yll:ylr], u'[xll:xlr, yll:ylr], 
				 title="Velocity u", xlabel="x", 
				 ylabel="y", aspect_ratio=1)
    p3 = heatmap(xc[xll:xlr], yc[yll:ylr], v'[xll:xlr, yll:ylr], 
				 title="Velocity v", xlabel="x", 
				 ylabel="y", aspect_ratio=1)
    p4 = heatmap(xc[xll:xlr], yc[yll:ylr], vel'[xll:xlr, yll:ylr], 
				 title="Velocity Magnitude",
				 xlabel="x", ylabel="y", aspect_ratio=1)
	p5 = heatmap(xc[xll:xlr], yc[yll:ylr], η'[xll:xlr, yll:ylr],
				 title="Bed elevation η", 
				 xlabel="x", ylabel="y", aspect_ratio=1)
    
    # Determine grid dimensions
    nx, ny = size(D)
    n_diag = min(nx, ny)  # for diagonal extraction
    

	# Plot difference slices
	if slice_angle == 45

    	# Extract diagonal slices (45° slice through the domain)
    	slice_h   = [D[i, i]   for i ∈ 1:n_diag]
    	slice_u   = [u[i, i]   for i ∈ 1:n_diag]
    	slice_v   = [v[i, i]   for i ∈ 1:n_diag]
    	slice_vel = [vel[i, i] for i ∈ 1:n_diag]
		slice_η   = [η[i, i]   for i ∈ 1:n_diag] 
    	#   
    	# Compute a coordinate along the 45° slice.
    	# For each diagonal point (xc[i], yc[i]) the distance from the start is:
    	s = [sqrt((xc[i] - xc[1])^2 + (yc[i] - yc[1])^2) for i in 1:n_diag]

	    # Create slice plots for each variable
    	p6 = plot(s, slice_h, lw=2, marker=:circle,
    	          xlabel="Distance along 45° slice", ylabel="D",
    	          title="Diagonal Slice of water depth D",
				  xlim=(2000.0, 3656.0),
				  ylim=(minimum(slice_h)-0.5, maximum(slice_h)+0.5))
    	p7 = plot(s, slice_u, lw=2, marker=:circle,
    	          xlabel="Distance along 45° slice", ylabel="u",
    	          title="Diagonal Slice of u",
				  xlim=(2000.0, 3656.0),
				  ylim=(minimum(slice_u)-0.1, maximum(slice_u)+0.1))
    	p8 = plot(s, slice_v, lw=2, marker=:circle,
    	          xlabel="Distance along 45° slice", ylabel="v",
    	          title="Diagonal Slice of v",
				  xlim=(2000.0, 3656.0),
				  ylim=(minimum(slice_v)-0.1, maximum(slice_v)+0.1))
    	p9 = plot(s, slice_vel, lw=2, marker=:circle,
    	          xlabel="Distance along 45° slice", ylabel="vel",
    	          title="Diagonal Slice of velocity magnitude",
				  xlim=(2000.0, 3656.0),
				  ylim=(minimum(slice_vel)-0.1, maximum(slice_vel)+0.1))
		p10 = plot(s, slice_η, lw=2, marker=:circle,
				  xlabel="Distance along 45° slice", ylabel="η",
				  title="Diagonal slice of bed elevation η",
				  xlim=(2000.0, 3656.0),
				  ylim=(minimum(slice_η)-0.05, maximum(slice_η)+0.05))
		@infiltrate false

	elseif slice_angle == 0
		# Extract section along x
    	slice_h   = [  D[i, Int64(ceil(ny/2))] for i in 1:n_diag]
    	slice_u   = [  u[i, Int64(ceil(ny/2))] for i in 1:n_diag]
    	slice_v   = [  v[i, Int64(ceil(ny/2))] for i in 1:n_diag]
    	slice_vel = [vel[i, Int64(ceil(ny/2))] for i in 1:n_diag]
		s = xc

    	# Create slice plots for each variable
    	p5 = plot(s, slice_h, lw=2, marker=:circle,
    	          xlabel="Distance along $slice_angle ° slice", ylabel="h",
    	          title="Diagonal Slice of h")
    	p6 = plot(s, slice_u, lw=2, marker=:circle,
    	          xlabel="Distance along $slice_angle ° slice", ylabel="u",
    	          title="Diagonal Slice of u")
    	p7 = plot(s, slice_v, lw=2, marker=:circle,
    	          xlabel="Distance along $slice_angle ° slice", ylabel="v",
    	          title="Diagonal Slice of v")
    	p8 = plot(s, slice_vel, lw=2, marker=:circle,
    	          xlabel="Distance along $slice_angle ° slice", ylabel="vel",
    	          title="Diagonal Slice of vel")
	elseif slice_angle == 90
		# Extract section along y
    	slice_h   = [  D[Int64(ceil(nx/2)), i] for i in 1:n_diag]
    	slice_u   = [  u[Int64(ceil(nx/2)), i] for i in 1:n_diag]
    	slice_v   = [  v[Int64(ceil(nx/2)), i] for i in 1:n_diag]
    	slice_vel = [vel[Int64(ceil(nx/2)), i] for i in 1:n_diag]
		s = yc

    	# Create slice plots for each variable
    	p5 = plot(s, slice_h, lw=2, marker=:circle,
    	          xlabel="Distance along $slice_angle ° slice", ylabel="h",
    	          title="Diagonal Slice of h")
    	p6 = plot(s, slice_u, lw=2, marker=:circle,
    	          xlabel="Distance along $slice_angle ° slice", ylabel="u",
    	          title="Diagonal Slice of u")
    	p7 = plot(s, slice_v, lw=2, marker=:circle,
    	          xlabel="Distance along $slice_angle ° slice", ylabel="v",
    	          title="Diagonal Slice of v")
    	p8 = plot(s, slice_vel, lw=2, marker=:circle,
    	          xlabel="Distance along $slice_angle ° slice", ylabel="vel",
    	          title="Diagonal Slice of vel")		  
	end
    
	# build the title of the plot
	plot_title  = plot(title = "Configuration at time: $time s",
						titlefont = 20,
        				framestyle = :none,
        				grid = false,
        				showaxis = false)

    # Combine heatmaps in one column and slices in the other.
    # Arrange them in a layout with 4 rows and 2 columns.
	# my_layout = @layout [tt
    # a{0.3w} b{0.7w}
    # c{0.3w} d{0.7w}
    # e{0.3w} f{0.7w}
    # g{0.3w} h{0.7w}
	# ]

	my_layout = @layout [a{0.005h}; 
				[b{0.5w} c{0.5w}]; 
				[d{0.5w} e{0.5w}]; 
				[f{0.5w} g{0.5w}]; 
				[h{0.5w} i{0.5w}]; 
				[j{0.5w} k{0.5w}]]
	
    display(plot(plot_title, p1, p6, p2, p7, p3, p8, p4, p9, p5, p10, layout=my_layout, size=(1400,1000),
			left_margin = 18mm, bottom_margin = 5mm, top_margin = 5mm))

	if do_save
		savefig("plotting/figures/dambreak_20s.png")
		
		# Save data for further comparison
		# @save "output/simulation_data_H.jld2" xc yc D u v lx ly timeout
		# @load "simulation_data.jld2" xc yc h u v lx ly timeout
	end
end

@views function plot_conicaldune(xc, yc, Q::Array{Float64, 3}, time_flag, flag; do_save = false)
	# Plot the bed
	# Q = permutedims(Q, (2,3,1))
	H  = Q[:, :, 1]
	η  = Q[:, :, 4]
	D  = H .- η

	if flag == 0
		title = plot(title="Time = $time_flag s", titlefont=20,
					framestyle = :none, grid = false, showaxis = false)
		colorlimits1 = (minimum(D), maximum(D))
		colorlimits2 = (minimum(D), maximum(D))
	elseif flag == 1
		title = plot(title="Time = $time_flag s, steady flow", titlefont=20,
					framestyle = :none, grid = false, showaxis = false)
		colorlimits1 = (0.097, 0.101)
		colorlimits2 = (9.997, 10.005)
	elseif flag == 2
		title = plot(title="Time = $time_flag s, final configuration", titlefont=20,
					framestyle = :none, grid = false, showaxis = false)
		colorlimits1 = (0.097, 0.110)
		colorlimits2 = (9.980, 10.001)
	end

	p1 = heatmap(xc, yc, η', aspect_ratio=1,
				title="Bed elevation η [m]", xlabel="x", ylabel="y",
				clim=colorlimits1)
	p2 = heatmap(xc, yc, H', aspect_ratio=1,
				title="Water elevation H [m]", xlabel="x", ylabel="y")
	p3 = heatmap(xc, yc, D', aspect_ratio=1,
				title="Water depth D [m]", xlabel="x", ylabel="y", 
				clim=colorlimits2)
				# @printf("maximum water depth: %.3f \n", maximum(D))

	@infiltrate false
	mylayout = @layout [title{0.1h}; [a b c]]
	display(plot(title, p1, p2, p3, size=(1800, 660), 
				bottom_margin = 3mm, 
				left_margin = 10mm,
				layout=mylayout))

	if do_save
		if flag == 0
			savefig("output/conicaldune_IC.png")
		elseif flag == 1
			savefig("output/conicaldune_steadyflow.png")
			@save "output/conicaldune_steadyflow.jld2" xc yc Q time_flag
		elseif flag == 2
			savefig("output/conicaldune_finaltime.png")
			@save "output/conicaldune_finaltime.jld2" xc yc Q time_flag
		end
	end
end

@views function plot3D_conicaldune(xc, yc, Q, time_flag; do_save = false)
	H  = Q[:, :, 1]
	η  = Q[:, :, 4]
	D  = H .- η

	# 	p1 = surface(xc, yc, H)
	p1 = surface(xc, yc, η; size=(1300, 700))
	display(p1)

	nothing
end

@views function plot_bed(xc, yc, Q, time, file_name, output_file_name, ::Val{1}; do_save = false)
	timeh = time / 60 / 60

	# @printf("\nmax η = %.5f, min η = %0.5f \n", maximum(Q[:,:,4]), minimum(Q[:,:,4]))
	plt = heatmap(xc, yc, Q[4, :, :]'; 
		title="$file_name, time = $timeh h", 
		xlabel="x coordinate", ylabel="y coordinate",
		colorbar_title="bed elevation [m]",
		size=(1000, 1000))

	plt = contour!(xc, yc, Q[4, :, :]';
    	levels=20,
    	linewidth=0.5,
    	c=:white)

	# display(plot(plt, aspect_ratio=1))
	display(plt)

	if do_save
		output_path = string(pwd(), "\\figures\\", output_file_name, ".png")
		savefig(output_path)
	end

	return
end

@views function plot_water(xc, yc, Q, time, file_name, output_file_name, ::Val{1}; do_save = false)
	timeh = time / 60 / 60

	# @printf("\nmax η = %.5f, min η = %0.5f \n", maximum(Q[:,:,4]), minimum(Q[:,:,4]))
	plt = heatmap(xc, yc, Q[1, :, :]'; 
		title="$file_name, time = $timeh h", 
		xlabel="x coordinate", ylabel="y coordinate",
		colorbar_title="water elevation [m]",
		size=(1000, 1000))

	plt = contour!(xc, yc, Q[1, :, :]';
    	levels=20,
    	linewidth=0.5,
    	c=:white)

	display(plot(plt, aspect_ratio=1))

	if do_save
		output_path = string(pwd(), "\\figures\\", output_file_name, ".png")
		savefig(output_path)
	end

	return nothing
end

@views function plot_bed(xc, yc, Q, time, file_name, output_file_name, ::Val{2}; do_save = false)
	timeh = time / 60 / 60

	# @printf("\nmax η = %.5f, min η = %0.5f \n", maximum(Q[:,:,4]), minimum(Q[:,:,4]))
	plt = heatmap(xc, yc, Q[:, :, 4]'; 
		title="$file_name, time = $timeh h", 
		xlabel="x coordinate", ylabel="y coordinate",
		colorbar_title="bed elevation [m]",
		size=(1000, 1000))

	plt = contour!(xc, yc, Q[:, :, 4]';
    	levels=20,
    	linewidth=0.5,
    	c=:white)

	display(plot(plt, aspect_ratio=1))

	if do_save
		output_path = string(pwd(), "\\output\\", file_name, ".png")
		savefig(output_path)
	end

	return nothing
end

@views function plot_uniformflow(xc, yc, Q, time, file_name, output_file_name, ::Val{1}; do_save = false)
	# This function will plot a slice along x at y = ly/2
	
	# load the file, make the plot, than reuse everything
	Q = permutedims(Q, (3,1,2))

	@printf("\nmax η = %.5f, min η = %0.5f \n", maximum(Q[4,:,:]), minimum(Q[4,:,:]))
	@printf("\nmax H = %.5f, min H = %0.5f \n", maximum(Q[1,:,:]), minimum(Q[1,:,:]))
	ny = length(yc)
	yslice = Int64(ceil(0.5*ny))
	timeh = time/60/60

	p1 = plot(xc, Q[1, :, yslice];
				label=L"Water\ elevation", 
				color=:blue, linewidth=2.0
	)
	p1 = plot!(xc, Q[4, :, yslice]; 
				label=L"bed\ elevation",
				xlabel=L"x\ coordinate\ [m]", ylabel=L"Elevation\ [m]",
				color=:red, linewidth=2.0
	)

	p2 = plot(xc, Q[2,:,yslice];
				label=L"x\ discharge",
				xlabel=L"x\ coordinate\ [m]", ylabel=L"Unit\ discharge\ [m2/s]",
				color=:blue, linewidth=2.0,
				ylim=(-0.1, 1.5), legend=:right
	)
	p2 = plot!(xc, Q[3,:,yslice];
				label=L"y\ discharge",
				color=:red, linewidth=2.0
	)
				
	display(plot(p1, p2, layout=(2,1), size=(800, 400), bottom_margin=2mm, left_margin=2mm))
	savefig("images\\uniformflow.pdf")
	if do_save
		output_path = string(pwd(), "\\figures\\", output_file_name, ".png")
		savefig(output_path)
	end

	return
end

@views function plot_uniformflow(xc, yc, Q, time, file_name, output_file_name, ::Val{2}; do_save = false)
	# This function will plot a slice along x at y = ly/2
	
	# load the file, make the plot, than reuse everything
	Q = permutedims(Q, (3,1,2))

	@printf("\nmax η = %.5f, min η = %0.5f \n", maximum(Q[4,:,:]), minimum(Q[4,:,:]))
	@printf("\nmax H = %.5f, min H = %0.5f \n", maximum(Q[1,:,:]), minimum(Q[1,:,:]))

	nx = length(xc)
	xslice = Int64(ceil(0.5*nx))
	timeh = time/60/60
	p1 = plot(yc, Q[1, xslice, :];
				label="Water surface",
				title="$file_name, time = $timeh h"
	)
	p1 = plot!(yc, Q[4, xslice, :]; 
				label="bed elevation",
				xlabel="x coordinate [m]", ylabel="bottom elevation [m]"
	)

	p2 = plot(yc, Q[2, xslice, :];
				label="x discharge",
				xlabel="x coordinate [m]", ylabel="discharge [m2/s]"
	)
	p2 = plot!(yc, Q[3, xslice, :];
				label="y discharge"
	)
				
	display(plot(p1, p2, layout=(2,1)))

	if do_save
		output_path = string(pwd(), "\\figures\\", output_file_name, ".png")
		savefig(output_path)
	end

	return
end

@views function plot_slices(; do_save = false)
	# This function will plot a slice along x at y = ly/2
	
	# load the file, make the plot, than reuse everything
	@load "output/fin_state360.jld2" Qcpu xc yc lx ly time
	Q360 = Qcpu; xc360 = xc; yc360 = yc; lx360 = lx; ly360 = ly
	@load "output/fin_state180.jld2" Qcpu xc yc lx ly time
	Q3GP = Qcpu
	@load "output/fin_state_2GP.jld2" Qcpu xc yc lx ly time
	Q2GP = Qcpu
	@load "output/fin_state_1GP.jld2" Qcpu xc yc lx ly time
	Q1GP = Qcpu
	@load "output/Ini_steady_state180.jld2" Qcpu xc yc lx ly time
	QIC = Qcpu

	@printf("\nmax η = %.5f, min η = %0.5f \n", maximum(Q360[:,:,4]), minimum(Q360[:,:,4]))
	@printf("\nmax η = %.5f, min η = %0.5f \n", maximum(Q3GP[:,:,4]), minimum(Q3GP[:,:,4]))

	ny = length(yc)
	yslice = Int64(ceil(0.5*ny))
	yslice360 = yslice*2

	plt = plot(xc, Q3GP[:, yslice, 4]; 
				label="32400 pt, 3GP",
				xlabel="x coordinate [m]", ylabel="bottom elevation [m]",
				ylim = (0.0, 1.1))
	plt = plot!(xc, Q2GP[:, yslice, 4];
				label="32400 pt, 2GP")
	plt = plot!(xc, Q1GP[:, yslice, 4];
				label="32400 pt, 1GP")
	plt = plot!(xc360, Q360[:, yslice360, 4];
				label="129600 pt, 3GP")
	# plt = plot!(xc, QIC[:, yslice360, 4];
	# 			label="Initial condition", 
	# 			linestyle= :dot)
				
	display(plt)

	if do_save
		savefig("output/comparison.png")
	end

	return plt
end

function plot_checkpoints(; do_save=false)
	testcase = "barsevolution"
	folderpath = string(pwd(),  "\\DOT_GPU\\DOT2D_GPU\\output\\checkpoints\\")
	checkpoints = collect(range(0, step=6000, stop=102000))
	# push!(checkpoints, 53803)


	# save the initial condition
	filepath = folderpath * "$(testcase)_0.jld2"
	@load filepath Qcpu xc yc lx ly time
	Qcpu = permutedims(Qcpu, (3, 1, 2))
	QIC = Qcpu


	if testcase == "Xuniformflow"
		for it ∈ checkpoints
			filepath = folderpath * "$(testcase)_$(it).jld2"
			@load filepath Qcpu xc yc lx ly time
			plt = plot(xc, Qcpu[:, Int64(ceil(length(yc)/2)), 1];
					label="Water elevation", title = "time = $(round(time, digits=2)) s",
					xlabel="x coordinate [m]", ylabel="Elevation [m]")
			plt = plot!(xc, Qcpu[:, Int64(ceil(length(yc)/2)), 4];
					label="Bed elevation")
			display(plt)
		end
	elseif testcase == "Yuniformflow"
		for it ∈ checkpoints
			filepath = folderpath * "$(testcase)_$(it).jld2"
			@load filepath Qcpu xc yc lx ly time
			plt = plot(yc, Qcpu[Int64(ceil(length(xc)/2)), :, 1];
					label="Water elevation", title = "time = $(round(time, digits=2)) s",
					xlabel="y coordinate [m]", ylabel="Elevation [m]")
			plt = plot!(yc, Qcpu[Int64(ceil(length(xc)/2)), :, 4];
					label="Bed elevation")
			display(plt)
		end
	elseif testcase == "barsevolution"
		for it ∈ checkpoints
			filepath = folderpath * "$(testcase)_$(it).jld2"
			@load filepath Qcpu xc yc lx ly time
			Qcpu = permutedims(Qcpu, (3, 1, 2))
			
			# plt = heatmap(xc, yc, (Qcpu[4, :, :] .- QIC[4, :, :])';
			# 	title = "time = $(round(time, digits=2)) s",
			# 	xlabel="x coordinate [m]", ylabel="y coordinate [m]"
			# )
			# plt = contour!(xc, yc, (Qcpu[4,:,:] .- QIC[4, :, :])';
			# 	levels=20,
    		# 	linewidth=0.5,
    		# 	c=:white
			# )

			plt = heatmap(xc, yc, (Qcpu[4, :, :])';
				title = "time = $(round(time, digits=2)) s",
				xlabel="x coordinate [m]", ylabel="y coordinate [m]"
			)
			plt = contour!(xc, yc, (Qcpu[4,:,:])';
				levels=20,
    			linewidth=0.5,
    			c=:white
			)

			display(plt)

			if it == checkpoints[end] && do_save
				output_path = string(pwd(), "\\figures\\$(testcase)_$(it).png")
				savefig(output_path)
			end
		end
	elseif testcase == "Xconicaldune"
		# 
		# anim = @animate 
		for it ∈ checkpoints
			filepath = folderpath * "$(testcase)_$(it).jld2"
			@load filepath Qcpu xc yc lx ly time
			Qcpu = permutedims(Qcpu, (3,1,2))
			plt1 = heatmap(xc, yc, (Qcpu[1, :, :])';
				title = "Water elevation, Time = $(round(time, digits=1)) s",
				xlabel="x coordinate [m]", ylabel="y coordinate [m]",
				aspect_ratio=1)#,	clim=(9.95, 11.3))
			plt1 = contour!(xc, yc, (Qcpu[1,:,:])';
				levels=20,
    			linewidth=0.5,
    			c=:white
			)
			
			plt2 = heatmap(xc, yc, (Qcpu[4, :, :])';
				title = "Bottom elevation",
				xlabel="x coordinate [m]", ylabel="y coordinate [m]",
				aspect_ratio=1) #, clim=(-0.05, 1.1))
			plt2 = contour!(xc, yc, (Qcpu[4, :,:])';
				levels=20,
    			linewidth=0.5,
    			c=:white
			)

			plt = plot(plt1, plt2; layout=(1, 2), size=(1200, 500), left_margin=10mm)
			display(plt)
		end # =#
		if do_save
			output_path = string(pwd(), "\\figures\\$(testcase)_animation.gif")
			gif(anim, output_path, fps=16)
		end
	elseif testcase == "dambreak"
		# 
		anim = @animate for it ∈ checkpoints
			filepath = folderpath * "$(testcase)_$(it).jld2"
			@load filepath Qcpu xc yc lx ly time

			plt1 = heatmap(xc, yc, (Qcpu[1, :, :])';
				title = "Water elevation, Time = $(round(time, digits=1)) s",
				xlabel="x coordinate [m]", ylabel="y coordinate [m]",
				aspect_ratio=1)#,	clim=(9.95, 11.3))
			plt1 = contour!(xc, yc, (Qcpu[1,:,:])';
				levels=20,
    			linewidth=0.5,
    			c=:white
			)
			
			plt2 = heatmap(xc, yc, (Qcpu[4, :, :])';
				title = "Bottom elevation",
				xlabel="x coordinate [m]", ylabel="y coordinate [m]",
				aspect_ratio=1) #, clim=(-0.05, 1.1))
			plt2 = contour!(xc, yc, (Qcpu[4, :,:])';
				levels=20,
    			linewidth=0.5,
    			c=:white
			)

			plt = plot(plt1, plt2; layout=(1, 2), size=(1200, 500), left_margin=10mm)
			display(plt)
		end # =#
		if do_save
			output_path = string(pwd(), "\\figures\\$(testcase)_animation.gif")
			gif(anim, output_path, fps=8)
		end
	end
end

function plot_checkpoints_surface()
	testcase = "Barsevolution"
	folderpath = "output/checkpoints_MPM/"
	checkpoints = range(0, step=600000, stop=11400000)

	# save the initial condition
	filepath = folderpath * "$(testcase)_0.jld2"
	@load filepath Qcpu xc yc lx ly time
	Qinitial = Qcpu
	
	if testcase == "Barsevolution"
		for it ∈ checkpoints
			filepath = folderpath * "$(testcase)_$(it).jld2"
			@load filepath Qcpu xc yc lx ly time
			@infiltrate false
			plt = surface(xc, yc, (Qcpu[4, :, :]-Qinitial[4,:,:])';
					title = "time = $(round(time, digits=2)) s",
					xlabel="x coordinate [m]", ylabel="y coordinate [m]",
					zlabel="elevation [m]")
			display(plt)
		end
	end
end

function plot_section(xc, yc, Q, time, file_name, output_file_name, index::Int64; do_save = false, xbias = 0.0, ybias = 0.0, plot_diff = false)
	#= 
		angle: inclination of the section:
			- 90.0: vertical
			- 45.0: diagonal1 SO-NE
			- 0.0: horizontal
			- -45.0: diagonal2 NO-SE
			- -90.0: vertical
		bias: provide the pencertage of the distance from the center to the section:
			- xbias: along x, positive rightward
			- ybias: along y, positive topward
	=#
	if index == 1 
		ylabel="Water elevation [m]"
		ylabeldiff="Water elevation difference [m]"
	elseif index == 2 
		ylabel="x discharge [m2/s]"
		ylabeldiff="x discharge difference [m2/s]"
	elseif index == 3 
		ylabel="y discharge [m2/s]"
		ylabeldiff="y discharge difference [m2/s]"
	elseif index == 4 
		ylabel="Bottom elevation [m]"
		ylabeldiff="Bottom elevation difference [m]"
	else
		error("selected undefined index")
	end

	Q = permutedims(Q, (3,1,2))

	nx, ny = length(xc), length(yc)
	spacing = (xc[2] - xc[1]) == (yc[2] - yc[1]) ? xc[2] - xc[1] : error("non square domain!")

	# Define the center of the sections due to biases (e.g. the point all the sections are 
	# passing through)
	nxhalf = Int64(floor(nx/2))
	nyhalf = Int64(floor(ny/2))
	center = [Int64(floor(nx/2)); Int64(floor(ny/2))]
	center[1] += xbias ≥ nxhalf ? biasfundown(xbias, nx) : biasfunup(xbias, nx)
	center[2] += ybias ≥ nyhalf ? biasfundown(ybias, ny) : biasfunup(ybias, ny)
	if center[1] == 0
		center[1] = 1
	end
	if center[2] == 0
		center[2] = 1
	end
	# center .+= [biasfun(xbias, nx); biasfun(ybias, ny)]

	Qplt = @view Q[index,:,:]

	serieL = Qplt[center[1], 1:nyhalf]
	serieR = reverse(Qplt[center[1], nyhalf+1:ny])
	seriediff1 = serieL .- serieR
	# @show serieL[1], serieL[2]
	# @show serieR[1], serieR[2]

	# vertical slice
	p1 = plot(yc, Qplt[center[1], :];
		title="Vertical section",
		xlabel="y coordinate [m]", ylabel=ylabel,
		color=:red, legend=false
	)

	# diagonal1 slice SW-NE
	diagonal1, diag_plt1 = diagonalfun(Qplt, center, spacing, Val(1))
	p2 = plot(diagonal1[1,:], diagonal1[2,:];
		title="diagonal SW-NE section",
		xlabel="diagonal coordinate [m]", ylabel=ylabel,
		color=:blue, legend=false
	)

	# max1 = maximum(Q(1, :, 100:256))
	# max2 = maximum(Q(1, :, 256:412))
	# @printf("max left = %f, max right = %f \n", max1, max2)
	
	serieL = Qplt[1:nxhalf, center[2]]
	serieR = reverse(Qplt[nxhalf+1:nx, center[2]])
	seriediff2 = serieL .- serieR

	ylimL = min(minimum(seriediff1), minimum(seriediff2))
	ylimR = max(maximum(seriediff1), maximum(seriediff1))
	xlimL = 0.0
	xlimR = xc[Int(floor(ny/2))]

	pserie1 = plot(yc[1:nyhalf], seriediff1; 
		title="difference vertical section", legend=false,
		xlabel="distance from the boundary [m]",
		ylabel=ylabeldiff,
		xlim=(xlimL, xlimR))
		#ylim=(ylimL, ylimR),
		

	pserie2 = plot(xc[1:nxhalf], seriediff2; 
		title="difference horizontal section", legend=false,
		xlabel="distance from the boundary [m]",
		ylabel=ylabeldiff,
		xlim=(xlimL, xlimR))
		#ylim=(ylimL, ylimR),
		
	# horizontal slice 
	# @show maximum(Qplt[:, center[2]])
	p3 = plot(xc, Qplt[:, center[2]];
		title="Horizontal section",
		xlabel="x coordinate [m]", ylabel=ylabel,
		color=:green, legend=false
	)

	# diagonal2 slice NW-SE
	diagonal2, diag_plt2 = diagonalfun(Qplt, center, spacing, Val(2))
	@infiltrate false
	p4 = plot(diagonal2[1,:], diagonal2[2,:];
		title="diagonal NW-SE section",
		xlabel="diagonal coordinate [m]", ylabel=ylabel,
		color=:black, legend=false
	)

	p0 = plot_surface(xc, yc, Q, file_name, index)
	p0 = vline!([xc[center[1]]]; 
		color=:red, linewidth=1, label="Vertical section")
	p0 = plot!(diag_plt1[1,:], diag_plt1[2,:];
		color=:blue, linewidth=1, label="diagonal SW-NE section",
		xlim=(0.0, xc[end]), ylim=(0.0, yc[end]))
	p0 = hline!([yc[center[2]]];
		color=:green, linewidth=1, label="Horizontal section")
	p0 = plot!(diag_plt2[1,:], diag_plt2[2,:];
		color=:black, linewidth=1, label="diagonal NW-SE section",
		legend=:outertop
	)

	if plot_diff
		my_layout = @layout [
		     a{0.6h} [b{0.5h} 
			 		   d{0.5h}  ];
		    [ c{0.2h} e{0.2h} ];
			[ f{0.2h} g{0.2h} ];
		]
	
		display(plot(p0, p1, p3, p2, p4, pserie1, pserie2; 
			layout=my_layout, size=(1200, 900), 
			left_margin = 10mm, right_margin=10mm, top_margin = 10mm)
		)
	else
		my_layout = @layout [
		     a{0.7h} [b{0.5h} 
			 		   d{0.5h}  ];
		    [ c{0.26h} e{0.26h} ];
		]
	
		display(plot(p0, p1, p3, p2, p4; 
			layout=my_layout, size=(1200, 900), 
			left_margin = 10mm, right_margin=10mm, top_margin = 10mm)
		)
	end
	
	if do_save
		output_path = string(pwd(), "\\figures\\sections_", output_file_name, ".png")
		savefig(output_path)
	end

	return nothing
end

biasfunup(bias, n)::Int64   = floor(0.5*n * (bias / 100))
biasfundown(bias, n)::Int64 =  ceil(0.5*n * (bias / 100))

function diagonalfun(vect, center, spacing, ::Val{1})
	N = length(vect[:, 1])		# number of points in each direction
	n = minimum(center) + (N-maximum(center)) # number of points on the diagonal
	start = N - n
	diag_plt = zeros(Float64, 2, n)

	diagonal = zeros(Float64, 2, n)
	diagonal[1,:] = [sqrt(2)*spacing * (i-1) + spacing/2 for i ∈ 1:n]
	if center[1] > center[2]
		diagonal[2, :] = [vect[i, i-start] 	for i ∈ start+1:N]
		diag_plt[1, :] = [i*spacing 		for i ∈ start+1:N]
		diag_plt[2, :] = [(i-start)*spacing for i ∈ start+1:N]
	elseif center[1] < center[2]
		diagonal[2, :] = [vect[i-start, i] 	for i ∈ start+1:N]
		diag_plt[1, :] = [(i-start)*spacing for i ∈ start+1:N]
		diag_plt[2, :] = [i*spacing 		for i ∈ start+1:N]
	else
		diagonal[2, :] = [vect[i, i] 	for i ∈ 1:N]
		diag_plt[1, :] = [i*spacing 	for i ∈ start+1:N]
		diag_plt[2, :] = [i*spacing 	for i ∈ start+1:N]
	end

	return diagonal, diag_plt
end

function diagonalfun(vect, center, spacing, ::Val{2})
	N = length(vect[:, 1])		# number of points in each direction
	# n = minimum(center) + (N-maximum(center)) # number of points on the diagonal
	n = center[1] + center[2]
	n = center[1] + center[2] > N ? 2*N - center[1] - center[2] : center[1] + center[2]	
	
	diag_plt = zeros(Float64, 2, n)
	diagonal = zeros(Float64, 2, n)

	diagonal[1,:] = [sqrt(2)*spacing * (i-1) + spacing/2 for i ∈ 1:n]
	if center[1] + center[2] < N
		diagonal[2, :] = [vect[i, n+1-i] 	for i ∈ 1:n]
		diag_plt[1, :] = [i*spacing 		for i ∈ 1:n]
		diag_plt[2, :] = [(n+1-i)*spacing 	for i ∈ 1:n]
	elseif center[1] + center[2] > N
		start = N - n
		diagonal[2, :] = [vect[i, N-(i-start+1)] 	for i ∈ start+1:N]
		diag_plt[1, :] = [i*spacing 				for i ∈ start+1:N]
		diag_plt[2, :] = [(N-(i-start+1))*spacing	for i ∈ start+1:N]
	elseif n == N
		diagonal[2, :] = [vect[i, N-i+1] 	for i ∈ 1:N]
		diag_plt[1, :] = [i*spacing 		for i ∈ 1:N]
		diag_plt[2, :] = [(N-i+1)*spacing	for i ∈ 1:N]	
	end

	return diagonal, diag_plt
end

@views function plot_surface(xc, yc, Q, file_name, index::Int64; do_save = false)

	if index == 1 
		title="Water elevation overview\n$(file_name)"
	elseif index == 2 
		title="x discharge overview\n$(file_name)"
	elseif index == 3 
		title="y discharge overview\n$(file_name)"
	elseif index == 4 
		title="Bottom elevation overview\n$(file_name)"
	else
		error("selected undefined index")
	end

	# @printf("\nmax η = %.5f, min η = %0.5f \n", maximum(Q[:,:,4]), minimum(Q[:,:,4]))
	plt = heatmap(xc, yc, Q[index, :, :]'; 
		title=title, 
		xlabel="x coordinate", ylabel="y coordinate",
		colorbar_title="bed elevation [m]",
		size=(1000, 1000), aspect_ratio=1)

	plt = contour!(xc, yc, Q[index, :, :]';
    	levels=20,
    	linewidth=0.5,
    	c=:white)

	return plt
end

function plot_x_section(xc, yc, Q, time, file_name, output_file_name, index::Int64; do_save = false, xbias = 0.0, ybias = 0.0, plot_diff = false)
	
	if index == 1 
		ylabel="Water elevation [m]"
		ylabeldiff="Water elevation difference [m]"
	elseif index == 2 
		ylabel="x discharge [m2/s]"
		ylabeldiff="x discharge difference [m2/s]"
	elseif index == 3 
		ylabel="y discharge [m2/s]"
		ylabeldiff="y discharge difference [m2/s]"
	elseif index == 4 
		ylabel="Bottom elevation [m]"
		ylabeldiff="Bottom elevation difference [m]"
	else
		error("selected undefined index")
	end

	nx, ny = length(xc), length(yc)
	nxhalf = Int64(floor(nx/2))
	nyhalf = Int64(floor(ny/2))
	center = [nxhalf; nyhalf]

	Qplt = @view Q[index,:,:]

	# horizontal slice 
	@show maximum(Qplt[:, center[2]])
	p3 = plot(xc, Qplt[:, center[2]];
		title="Horizontal section",
		xlabel="x coordinate [m]", ylabel=ylabel,
		color=:green, legend=false
	)
	display(p3)
	return nothing
end

function prova()
	# -----------------------------
	# 1) Definizione griglia
	# -----------------------------
	nx = 20
	ny = 20

	xc = range(0, 1, length=nx)      # asse x
	yc = range(0, 1, length=ny)      # asse y

	# meshgrid (stile Julia)
	X = repeat(xc', ny, 1)           # (ny, nx)
	Y = repeat(yc, 1, nx)            # (ny, nx)

	# -----------------------------
	# 2) Campo di velocità
	#    solo componente u(x,y)
	# -----------------------------
	# esempio fisico semplice
	U = sin.(2π .* X) .* cos.(2π .* Y)   # (ny, nx)
	V = zeros(size(U))                   # nessuna velocità verticale

	# -----------------------------
	# 3) Plot del campo vettoriale
	# -----------------------------
	plt = quiver(
	    X, Y,
	    quiver = (U, V),
	    aspect_ratio = 1,
	    xlabel = "x",
	    ylabel = "y",
	    title = "Campo di velocità (solo u)"
	)

	display(plt)
	return
end

function plot_box(x, h, title, color, label; legend_flag=false)
	width_mm = 80
	height_mm = 50
	dpi = 96

	px_w = round(Int, width_mm/25.4 * dpi)
	px_h = round(Int, height_mm/25.4 * dpi)
	# @show px_w px_h
	plt = plot(x, h;
		title=title, titlefontsize=9, 
		legend=legend_flag, legendfontsize=5, label=label,	
		color=color, linewidth=1.0,
		xlabel=L"x\ coordinate [m]", ylabel=L"Water\ depth\ [m]",
		labelfontsize=8, tickfontsize=6,
		size=(px_w, px_h), dpi=300
	)

	return plt 
end

function plot_box!(plt, x, h, color, marker, label, skip, ::Val{1})
	n = length(x)
	xplt = []
	hplt = []
	for i ∈ 1:n
		if iszero(mod(i,skip))
			push!(xplt, x[i])
			push!(hplt, h[i])
		end
	end

	plt = plot!(plt, xplt, hplt;
		color=color, seriestype=:scatter, markershape=marker, 
		markersize=1.3, markerstrokecolor=color, #, markersrokewidth=0.0
		label=label
	)
	# 
	# linestyle=marker
	return plt 
end

function plot_box!(plt, x, h, color, marker, label, skip, ::Val{2})
	n = length(x)
	xplt = []
	hplt = []
	for i ∈ 1:n
		if iszero(mod(i,skip))
			push!(xplt, x[i])
			push!(hplt, h[i])
		end
	end

	plt = plot!(plt, xplt, hplt;
		color=color, linestyle=marker, linewisth=1, #seriestype=:scatter, markershape=marker, 
		# markersize=1.2, markerstrokecolor=color, #, markersrokewidth=0.0
		label=label
	)
	# 
	# 
	return plt 
end

function plot_lakeatrest(Q, xc, yc; dosave = false)
	# plot the bottom
	η = Q[:,:,4]
	η = reverse(η, dims=(1,2))
	plt1 = surface(xc, yc, η;
			camera=(30, 30), xlabel=L"x\ coordinate\ [m]",
			ylabel=L"y\ coordinate\ [m]", zlabel=L"Bottom\ elevation\ [m]",
			zlim=(1.8, 5.5)
	)
	display(plt1)
	savefig("images\\bed_lakeatrest.pdf")

	# plot water surface
	nx, ny = length(xc), length(yc) 
	xhalf, yhalf = Int64(nx/2), Int64(ny/2)

	H = Q[:,:,1]
	small = 1.e-15
	base = 0.0
	plt2 = plot(yc, H[:, xhalf].-10.0; 
		# xlabel=L"x\ coordinate\ [m]", 
		# ylabel=L"Water\ elevation\ [m]", 
		ylim=(base-small, base+small), label=L"Water\ elevation\ -\ 10.0",
		# legend=false, 
		color=:blue, linewidth=1.5)
	plt3 = plot(xc, H[:, yhalf].-10.0; 
		# xlabel=L"y\ coordinate\ [m]", 
		# ylabel=L"Water\ elevation\ [m]", 
		ylim=(base-small, base+small), label=L"Water\ elevation\ -\ 10.0",
		# legend=false, 
		color=:blue, linewidth=1.5)
	qx = Q[:,:,2] 
	plt4 = plot(xc, qx[:, yhalf]; 
		# xlabel=L"x\ coordinate\ [m]", 
		# ylabel=L"x\ discharge\ [m^3/s]", 
		ylim=(base-small, base+small), #, legend=false
		label=L"x\ discharge", 
		color=:blue, linewidth=1.5)
	qy = Q[:,:,3]
	plt5 = plot(xc, qy[:, yhalf]; 
		xlabel=L"y\ coordinate\ [m]", # ylabel=L"y\ discharge\ [m^3/s]", 
		ylim=(base-small, base+small), #, legend=false
		label=L"y\ discharge",
		color=:blue, linewidth=1.5)

	# display(plot(plt2, plt3, plt4, plt5; layout=(4,1), size=(800, 500)))
	# savefig("images\\lakeatrest_final.pdf")
	return nothing
end

function plot_Xdb(xc, yc, Q, index; dosave=false)

	# plt = surface(xc, yc, Q[:,:,index]; 
	# 	xlabel=L"x\ coordinate\ [m]", ylabel=L"x\ coordinate\ [m]", 
	# )
	
	# plt = heatmap(xc, yc, Q[:,:,index]'; 
	# 	xlabel=L"x\ coordinate\ [m]", ylabel=L"y\ coordinate\ [m]", 
	# 	colorbar_title=L"Water\ elevation\ [m]"
	# )

	# display(plot(plt, size=(430,400) #, aspect_ratio=1, bottom_margin=-5mm
	# ))
	# savefig("images\\1D_dambreak_IC.pdf")

	# load data of the 3 simulations
	file_path = string(pwd(), "\\DOT_GPU\\DOT2D_GPU\\output\\Xdb_1024pt_1gp.jld2")
	@load file_path Qcpu xc yc lx ly time
	Q1 = Qcpu

	file_path = string(pwd(), "\\DOT_GPU\\DOT2D_GPU\\output\\Xdb_1024pt_2gp.jld2")
	@load file_path Qcpu xc yc lx ly time
	Q2 = Qcpu

	file_path = string(pwd(), "\\DOT_GPU\\DOT2D_GPU\\output\\Xdb_1024pt_3gp.jld2")
	@load file_path Qcpu xc yc lx ly time
	Q3 = Qcpu

	# plot sections along x
	plt1 = plot(xc, Q1[:, 512, 1];
		# title="Horizontal section",
		# xlabel=L"x\ coordinate\ [m]", 
		ylabel=L"Water\ elevation\ [m]",
		color=:blue, label=L"1\ GP", linestyle=:dot,
		linewidth=1.5
	)

	plt1 = plot!(plt1, xc, Q2[:, 512, 1];
		# title="Horizontal section",
		# xlabel=L"x\ coordinate\ [m]", 
		ylabel=L"Water\ elevation\ [m]",
		color=:red, label=L"2\ GP", linestyle=:dot,
		linewidth=1.5, legend=false
	)

	plt1 = plot!(plt1, xc, Q3[:, 512, 1];
		# title="Horizontal section",
		#xlabel=L"x\ coordinate\ [m]", 
		ylabel=L"Water\ elevation\ [m]",
		color=:green, label=L"3\ GP", linestyle=:dot,
		linewidth=1.5 #, marker=:diamond
	)

	plt2 = plot(xc, Q1[:, 512, 4];
		# title="Horizontal section",
		# xlabel=L"x\ coordinate\ [m]",
		ylabel=L"Bottom\ elevation\ [m]",
		color=:blue, label=L"1\ GP", linestyle=:dot,
		linewidth=1.5, legend=false
	)

	plt2 = plot!(plt2, xc, Q2[:, 512, 4];
		# title="Horizontal section",
		#xlabel=L"x\ coordinate\ [m]", 
		ylabel=L"Bottom\ elevation\ [m]",
		color=:red, label=L"2\ GP", linestyle=:dot,
		linewidth=1.5
	)

	plt2 = plot!(plt2, xc, Q3[:, 512, 4];
		# title="Horizontal section",
		#xlabel=L"x\ coordinate\ [m]", 
		ylabel=L"Bottom\ elevation\ [m]",
		color=:green, label=L"3\ GP", linestyle=:dot,
		linewidth=1.5 #, marker=:diamond
	)

	plt3 = plot(xc, Q1[:, 512, 4];
		# title="Horizontal section",
		# xlabel=L"x\ coordinate\ [m]", 
		ylabel=L"Bottom\ elevation\ [m]",
		color=:blue, label=L"1\ GP", linestyle=:dot,
		linewidth=1.5
	)

	plt3 = plot!(plt3, xc, Q2[:, 512, 4];
		# title="Horizontal section",
		# xlabel=L"x\ coordinate\ [m]", 
		ylabel=L"Bottom\ elevation\ [m]",
		color=:red, label=L"2\ GP", linestyle=:dot,
		linewidth=1.5
	)

	plt3 = plot!(plt3, xc, Q3[:, 512, 4];
		# title="Horizontal section",
		xlabel=L"x\ coordinate\ [m]", ylabel=L"Bottom\ elevation\ [m]",
		color=:green, label=L"3\ GP", linestyle=:dot,
		linewidth=1.5 #, marker=:diamond
	)
	plt3 = plot!(plt3; xlim=(495, 515), legend=:bottomright)
	
	display(plot(plt1, plt2, plt3; layout=(3,1), size=(800, 500), left_margin=3mm))
	# savefig("images\\1d_dambreak_final.pdf")
	@show time
	return nothing
end

function plot_cd(xc1, yc1, Q1, xc2, yc2, Q2)
	lowlim = minimum(Q2[:,:,4])
	uplim = maximum(Q2[:,:,4])
	plt1 = plot_heatmap(xc1, yc1, Q1, 4)
	plt1 = plot!(plt1; ylabel=L"y\ coordinate", clim=(lowlim, uplim))
	plt2 = plot_heatmap(xc2, yc2, Q2, 4)
	plt2 = plot!(plt2; colorbar_title=L"elevation\ [m]", clim=(lowlim, uplim))

	display(plot(plt1, plt2; layout=(1,2), size=(700, 320), left_margin=2mm))
	savefig("images\\conicaldune_final_elevations.pdf")
	# plt3 = plot_surface(xc, yc, Q, 1)
	# plt3 = plot!(plt3; 
	# 	# title=L"Water\ elevation", 
	# 	ylabel=L"y\ coordinate")
	# plt3 = plot_surface!(plt3, xc, yc, Q, 4)
	# display(plt3)
	return nothing
end

function plot_cd(xc, yc, Q)
	plt1 = plot_heatmap(xc, yc, Q, 1)
	plt1 = plot!(plt1; title=L"Water\ elevation", ylabel=L"y\ coordinate")
	plt2 = plot_heatmap(xc, yc, Q, 4)
	plt2 = plot!(plt2; title=L"Bottom\ elevation", colorbar_title=L"elevation\ [m]")

	display(plot(plt1, plt2; layout=(1,2), size=(700, 330), left_margin=2mm))
	savefig("images\\conicaldune_IC.pdf")
	# plt3 = plot_surface(xc, yc, Q, 1)
	# plt3 = plot!(plt3; 
	# 	# title=L"Water\ elevation", 
	# 	ylabel=L"y\ coordinate")
	# plt3 = plot_surface!(plt3, xc, yc, Q, 4)
	# display(plt3)
	return nothing
end

@views function plot_heatmap(xc, yc, Q, index::Int64; do_save = false)
	# @printf("\nmax η = %.5f, min η = %0.5f \n", maximum(Q[:,:,4]), minimum(Q[:,:,4]))
	plt = heatmap(xc, yc, Q[:, :, index]'; 
		# title=title, 
		xlabel=L"x\ coordinate", 
		# ylabel=L"y\ coordinate",
		# colorbar_title="bed elevation [m]",
		# size=(1000, 1000), 
		aspect_ratio=1)

	plt = contour!(xc, yc, Q[:, :, index]';
    	levels=8,
    	linewidth=0.5,
    	c=:white)

	return plt
end

@views function plot_surface(xc, yc, Q, index::Int64; do_save = false)
	# @printf("\nmax η = %.5f, min η = %0.5f \n", maximum(Q[:,:,4]), minimum(Q[:,:,4]))
	plt = surface(xc, yc, Q[:, :, index]'; 
		# title=title, 
		xlabel=L"x\ coordinate", 
		# ylabel=L"y\ coordinate",
		# colorbar_title="bed elevation [m]",
		# size=(1000, 1000), 
		aspect_ratio=1)

	# plt = contour!(xc, yc, Q[:, :, index]';
    # 	levels=20,
    # 	linewidth=0.5,
    # 	c=:white)

	return plt
end

@views function plot_surface!(plt, xc, yc, Q, index::Int64; do_save = false)
	# @printf("\nmax η = %.5f, min η = %0.5f \n", maximum(Q[:,:,4]), minimum(Q[:,:,4]))
	plt = surface!(plt, xc, yc, Q[:, :, index]'; 
		# title=title, 
		xlabel=L"x\ coordinate", 
		# ylabel=L"y\ coordinate",
		# colorbar_title="bed elevation [m]",
		# size=(1000, 1000), 
		aspect_ratio=1)

	# plt = contour!(xc, yc, Q[:, :, index]';
    # 	levels=20,
    # 	linewidth=0.5,
    # 	c=:white)

	return plt
end

function plot_heights()
	file_path = string(pwd(), "\\DOT_GPU\\DOT2D_GPU\\output\\Xcd_RTX5090_176pt.jld2")
	@load file_path Qcpu xc yc lx ly time
	Q1 = Qcpu; xc1 = xc

	file_path = string(pwd(), "\\DOT_GPU\\DOT2D_GPU\\output\\Xcd_RTX5090_256pt.jld2")
	@load file_path Qcpu xc yc lx ly time
	Q2 = Qcpu; xc2 = xc

	file_path = string(pwd(), "\\DOT_GPU\\DOT2D_GPU\\output\\Xcd_RTX5090_304pt.jld2")
	@load file_path Qcpu xc yc lx ly time
	Q3 = Qcpu; xc3 = xc

	file_path = string(pwd(), "\\DOT_GPU\\DOT2D_GPU\\output\\Xcd_RTX5090_352pt.jld2")
	@load file_path Qcpu xc yc lx ly time
	Q4 = Qcpu; xc4 = xc

	@infiltrate false

	# horizontal slice 
	plt = plot(xc1, Q1[:, 88, 4];
		xlabel=L"x\ coordinate\ [m]", ylabel=L"Bottom\ elevation\ [m]",
		color=:green, label=L"30k"
	)

	plt = plot!(plt, xc2, Q2[:, 128, 4];
		color=:blue, label=L"60k"
	)

	plt = plot!(plt, xc3, Q3[:, 152, 4];
		color=:red, label=L"90k"
	)

	plt = plot!(plt, xc4, Q4[:, 176, 4];
		color=:black, label=L"120k"
	)

	plt = hline!(plt, [0.7180, 0.7180];
		linestyle=:dash, linewidth=0.8, color=:purple,
		label=L"Delft3D\ maximum\ elevation\ 30k"
	)
	
	plt = hline!(plt, [0.4581, 0.4518];
		linestyle=:dash, linewidth=0.8, color=:orange,
		label=L"BASEMENT\ maximum\ elevation\ 120k"
	)

	ic = zeros(Float64, 352)
	for i ∈ 1:352
		if 300 ≤ xc4[i] ≤ 500
			ic[i] = ICfun(xc4[i]) 
		else
			ic[i] = 0.1
		end
	end

	plt = plot!(plt, xc4, ic; 
		linestyle=:dash, linewidth=0.8, color=:gray,
		label=L"Initial\ elevation"
	)
	display(plot(plt, size=(800, 300), bottom_margin=5mm, left_margin=5mm))

	@show maximum(Q1[:,:,4]) maximum(Q2[:,:,4]) maximum(Q3[:,:,4]) maximum(Q4[:,:,4])

	savefig("images\\conicaldune_heights.pdf")
	return nothing
end

ICfun(x) = 0.1 +sin( (π*(x-300))/200 )^2 * sin( π/2 )^2