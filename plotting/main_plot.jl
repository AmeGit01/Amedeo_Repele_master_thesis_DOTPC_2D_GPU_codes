using Printf, JLD2, Infiltrator, MAT, Interpolations
using Plots, Plots.Measures, LaTeXStrings
using Dates, Random, LsqFit

function compute_spread_angle(η::Matrix{Float64}, xc, yc; level_fraction=0.4, n_sections=20)
	# ════════════════════════════════════════════════════════════════════════════
	# ESEMPIO 1: Calcola dune spreading angle (GIAMT_2D Section 5.1)
	# ════════════════════════════════════════════════════════════════════════════

	# Trova il picco della duna (max η)
	idx_max = argmax(η)
	i_peak, j_peak = idx_max[1], idx_max[2]
	x_peak, y_peak = xc[i_peak], yc[j_peak]

	println("═══════════════════════════════════════════════════════")
	println("DUNE PEAK LOCATION")
	println("═══════════════════════════════════════════════════════")
	@printf "Peak position: (%.1f, %.1f) m\n" x_peak y_peak
	@printf "Peak elevation: %.4f m\n" η[i_peak, j_peak]
	println()

	# Calcola spreading angle
	# α = arctan(lateral_spread / streamwise_distance)
	# Lateral spread = distanza trasversale delle iso-linee di η
	# Streamwise distance = distanza longitudinale

	# Trova contorno η = 0.15 m (soglia arbitraria)
	threshold = 0.5
	indices_above = findall(η .>= threshold)

	if length(indices_above) > 0
	    x_coords = [xc[idx[1]] for idx in indices_above]
	    y_coords = [yc[idx[2]] for idx in indices_above]
	
	    # Lateral spread (range in y)
	    lateral_spread = maximum(y_coords) - minimum(y_coords)
	
	    # Streamwise extent (range in x)
	    streamwise_extent = maximum(x_coords) - minimum(x_coords)
	
	    # Spreading angle
	    α_rad = atan(lateral_spread / streamwise_extent)
	    α_deg = rad2deg(α_rad)
	
	    println("DUNE SPREADING ANALYSIS")
	    println("═══════════════════════════════════════════════════════")
	    @printf "Threshold: %.2f m\n" threshold
	    @printf "Lateral spread: %.1f m\n" lateral_spread
	    @printf "Streamwise extent: %.1f m\n" streamwise_extent
	    @printf "Spreading angle α: %.2f°\n" α_deg
	    println()
	    @printf "Theoretical α (de Vriend): 21.787°\n"
	    @printf "Relative error: %.1f%%\n" abs(α_deg - 21.787)/21.787 * 100
	    println()
	end
end

function compute_spread_angle_gaussian(η::Matrix{Float64}, xc, yc; x_peak_init=400.0, y_peak_init=500.0)
    
    ip = argmin(abs.(xc .- x_peak_init))
    xp = x_peak_init
    yp = y_peak_init

    gauss1d = (y, p) -> p[1] .* exp.(-(y .- p[2]).^2 ./ (2 .* p[3]^2)) .+ p[4]

    σ_values = Float64[]
    x_values = Float64[]

    for i in ip+1 : size(η, 1)
        col = η[i, :]
        A0  = maximum(col) - minimum(col)
        σ0  = (yc[end] - yc[1]) / 8
        off = minimum(col)
        p0  = [A0, yp, σ0, off]

        try
            fit = curve_fit(gauss1d, yc, col, p0)
            σ = abs(fit.param[3])
            μ = fit.param[2]
            A = fit.param[1]
            if fit.converged && σ < (yc[end] - yc[1]) / 2 && σ > 0
                push!(σ_values, σ)
                push!(x_values, xc[i])
            end
        catch
            continue
        end
    end

    # ── DEBUG ──────────────────────────────────────────────────────
    println("Sezioni a valle usate: $(length(x_values)) su $(size(η,1) - ip)")
    if length(x_values) ≥ 2
        println("x range: $(x_values[1]) → $(x_values[end])")
        println("σ range: $(σ_values[1]) → $(σ_values[end])")
        println("σ/Δx primo punto:  $(σ_values[1]   / (x_values[1]   - xp))")
        println("σ/Δx ultimo punto: $(σ_values[end] / (x_values[end] - xp))")
        println("angolo primo punto:  $(rad2deg(2*atan(σ_values[1]   / (x_values[1]   - xp))))°")
        println("angolo ultimo punto: $(rad2deg(2*atan(σ_values[end] / (x_values[end] - xp))))°")
    end
    # ───────────────────────────────────────────────────────────────

    isempty(σ_values) && error("Nessun fit Gaussiano convergito a valle del picco iniziale")

    linear = (x, p) -> p[1] .* (x .- xp)
    fit_lin = curve_fit(linear, x_values, σ_values, [0.1])
    m = fit_lin.param[1]

    γ = rad2deg(2 * atan(m))

    return γ, x_values, σ_values, m
end

function spread_angle(zb, x, y; x0, y0, y_section, threshold=1e-4)

    # 1. trova indice della sezione y più vicina
    j = argmin(abs.(y .- y_section))

    # 2. estrai profilo lungo la sezione
    zb_sec = zb[j, :]

    # 3. rimuovi livello di base (importante!)
    zb_min = minimum(zb)
    zb_pert = zb_sec .- zb_min

    # 4. trova punti "attivi" sopra soglia
    idx = findall(zb_pert .> threshold)

    if isempty(idx)
        error("Nessuna perturbazione trovata alla sezione scelta")
    end

    # 5. punto più lontano (fronte della duna)
    i_front = maximum(idx)
    x_front = x[i_front]
    y_front = y[j]

    # 6. calcolo angolo
    dx = x_front - x0
    dy = abs(y_front - y0)

    α = rad2deg(atan(dy / dx))
	   # in radianti

    return α, (x_front, y_front)
end

function compute_spread_angle_isolinea(η::Matrix{Float64}, xc, yc; 
                                        x_peak_init=400.0, y_peak_init=500.0,
                                        half_width_fraction=0.5)
    # half_width_fraction=0.5 → misura la larghezza a metà altezza (FWHM)
    # che per un sin² corrisponde a un criterio geometrico ben definito

    ip = argmin(abs.(xc .- x_peak_init))
    xp = x_peak_init
    yp = y_peak_init

    half_widths = Float64[]
    x_values    = Float64[]

    for i in ip+1 : size(η, 1)
        col = η[i, :]
        
        col_min = minimum(col)
        col_max = maximum(col)
        
        # Salta sezioni piatte (duna non ancora arrivata o già passata)
        col_max - col_min < 1e-6 && continue
        
        threshold = col_min + half_width_fraction * (col_max - col_min)

        # Trova i due attraversamenti della soglia
        crossings = Float64[]
        for j in 1:length(col)-1
            if (col[j] - threshold) * (col[j+1] - threshold) ≤ 0
                t = (threshold - col[j]) / (col[j+1] - col[j])
                y_cross = yc[j] + t * (yc[j+1] - yc[j])
                push!(crossings, y_cross)
            end
        end

        length(crossings) < 2 && continue

        # Usa solo il crossing più basso e più alto (robusto a crossings multipli)
        half_width = (crossings[end] - crossings[1]) / 2
        half_width > 0 && push!(half_widths, half_width) 
		half_width > 0 && push!(x_values, xc[i])
    end

    isempty(half_widths) && error("Nessuna sezione valida trovata")

    # Fit lineare con offset: W(x) = W0 + m*(x - xp)
    linear_with_offset = (x, p) -> p[1] .+ p[2] .* (x .- xp)
    W0_init = half_widths[1]
    m_init  = (half_widths[end] - half_widths[1]) / (x_values[end] - x_values[1])
    fit_lin = curve_fit(linear_with_offset, x_values, half_widths, [W0_init, m_init])

    W0 = fit_lin.param[1]
    m  = fit_lin.param[2]

    # Angolo totale = 2 * atan(m) perché m è la pendenza del SEMI-angolo
    γ = rad2deg(2 * atan(m))

    @printf "W0 (semi-larghezza iniziale): %.2f m\n" W0
    @printf "Pendenza m: %.4f\n" m
    @printf "Angolo di spreading: %.3f°\n" γ

    return γ, x_values, half_widths, m, W0
end

@views function post_plots()
	# This function plots data saved from previous simulations

	#= xbias for testcases:
		- 1Ag: -15.0
		- 10Ag: 15.0
		- 100Ag: 70.0
		- 1000Ag: 20.0
	=#

	# Read data
	# file_name 	= "\\HYD_model\\output\\db_HLLC_992pt"
	file_name 	= "\\DOT_GPU\\DOT2D_GPU\\output\\Xcd_RTX5090_176pt"
	# file_name	= "db_prova_friction_localslopes"
	do_save 	= false
	plot_diff	= true
	val 		= 1
	index		= 1
	xbias 		= 0.0
	ybias 		= 0.0
	file_path = string(pwd(), file_name, ".jld2")
	@load file_path Qcpu xc yc lx ly time		# Generated with mobile bed code
	# @load file_path xc yc Qcpu timeout lx ly	# Generated with fixed bed code
	h = Qcpu[1, :, :]
	u = Qcpu[2, :, :] ./ h 
	v = Qcpu[3, :, :] ./ h  

	@show size(Qcpu)

	@infiltrate false
	output_file_name = if index == 1
		string(file_name, "_H")
	elseif index == 2
		string(file_name, "_qx")
	elseif index == 3
		string(file_name, "_qy")
	elseif index == 4
		string(file_name, "_η")
	end
	
	xc1 = xc 
	yc1 = yc 
	Q1  = Qcpu 

	file_name 	= "\\DOT_GPU\\DOT2D_GPU\\output\\Xcd_RTX5090_352pt"
	file_path = string(pwd(), file_name, ".jld2")
	@load file_path Qcpu xc yc lx ly time		
	@show size(Qcpu)
	@show maximum(Qcpu[:,:,4]) minimum(Qcpu[:,:,4])

	# Plot the data (time_flag = 2: final time)
	# plot_conicaldune(xc, yc, Qcpu, time, 2; do_save)
	# plot3D_conicaldune(xc, yc, Qcpu, time; do_save)
	# plot_checkpoints_surface()
	# plot_results(xc, yc, Qcpu, lx, ly, time; do_save=do_save)
	
	# plot_results(xc, yc, h, u, v, lx, ly, timeout)
	# @infiltrate false
	
	# plot_bed(xc, yc, Qcpu, time, file_name, output_file_name, Val(val); do_save=do_save)
	# plot_water(xc, yc, Qcpu, time, file_name, output_file_name, Val(val); do_save=do_save)

	# plot_uniformflow(xc, yc, Qcpu, time, file_name, output_file_name, Val(val); do_save=do_save)
	
	# plot_checkpoints(; do_save=do_save)

	# plot_section(xc, yc, Qcpu, time, file_name, output_file_name, index; do_save = do_save, xbias = xbias, ybias = ybias, plot_diff = plot_diff)
	
	# plot_x_section(xc, yc, Qcpu, time, file_name, output_file_name, index)
	
	# plot_lakeatrest(Qcpu, xc, yc)
	
	# plot_Xdb(xc, yc, Qcpu, index; dosave=false)

	# plot_cd(xc, yc, Qcpu)

	# plot_cd(xc1, yc1, Q1, xc, yc, Qcpu)
	
	plot_heights()
	nothing
end

@views function simulation_time()
	filename = "times_RTX5090"
	filepath = string(pwd(), "\\DOT_GPU\\DOT2D_GPU\\output\\", filename, ".jld2")
	@load filepath times

	# @show times[1,:]
	# @show times
	times_avg = []
	n_res = length(times[1,:])
	n_sims = length(times[:, 1])
	for i ∈ 1:n_res
		tmp = sum(times[:,i]) ./ n_sims
		push!(times_avg, tmp)
	end
	@printf("averaged timings [s]: (%.2f, %.2f, %.2f, %.2f)", times_avg[1], times_avg[2], times_avg[3], times_avg[4])
	
	return nothing
end

@views function plot_circular_dambreak(; cycle=true)	
	data = matread("plotting\\Reference_47.mat")
	xref = [data["xsave"][i] for i ∈ 1:1024]
	href = [data["hplot"][i] for i ∈ 1:1024]
	title = L"Time\ =\ 0.4\ s"
	label = L"Reference"
	plt = plot_box(xref, href, title, :black, label; legend_flag = true)
	
	# DOT
	data = @load "HYD_model\\output\\db_fb_112pt.jld2" xc yc Qcpu timeout lx ly
	half = Int64(length(xc)/2)
	h = Qcpu[:, half, 1]	
	label = L"DOT\ 112\ pts"
	plt = plot_box!(plt, xc, h, :red, :dash, label, 1, Val(2)) # :dash
	
	data = @load "HYD_model\\output\\db_fb_320pt.jld2" xc yc Qcpu timeout lx ly
	half = Int64(length(xc)/2)
	h = Qcpu[:, half, 1]	
	label = L"DOT\ 320\ pts"
	plt = plot_box!(plt, xc, h, :red, :dot, label, 4, Val(2))
	
	# HLLC
	data = @load "HYD_model\\output\\db_HLLC_112pt.jld2" xc yc Qcpu timeout lx ly
	half = Int64(length(xc)/2)
	h = Qcpu[:, half, 1]	
	label = L"HLLC\ 112\ pts"
	plt = plot_box!(plt, xc, h, :blue, :dash, label, 1, Val(2)) # : dashdot
	
	data = @load "HYD_model\\output\\db_HLLC_320pt.jld2" xc yc Qcpu timeout lx ly
	half = Int64(length(xc)/2)
	h = Qcpu[:, half, 1]	
	label = L"HLLC\ 320\ pts"
	plt = plot_box!(plt, xc, h, :blue, :dot, label, 4, Val(2))

	# display(plt)
	# savefig("plot17.pdf")

	# tutti i plot con ciclo
	times = ["04", "07", "14", "35", "47"]
	titles = [L"Time\ =\ 0.4\ s", L"Time\ =\ 0.7\ s",
			  L"Time\ =\ 1.4\ s", L"Time\ =\ 3.5\ s", L"Time\ =\ 4.7\ s"]
	mesh_res = ["704", "320"] # 704 992
	
	
	label320 = L"DOT\ 320\ pts"
	if cycle
		for plots ∈ 1:5
			# Reference
			if plots == 2
				filespath = string("plotting\\Reference_", times[plots], ".mat")
				data = matread(filespath)
				xref = [data["xsave"][i] for i ∈ 1:1024]
				href = [data["hplot"][i] for i ∈ 1:1024]
				label = L"Reference"
				plt = plot_box(xref, href, titles[plots], :black, label; legend_flag=true)
			else
				filespath = string("plotting\\Reference_", times[plots], ".mat")
				data = matread(filespath)
				xref = [data["xsave"][i] for i ∈ 1:1024]
				href = [data["hplot"][i] for i ∈ 1:1024]
				plt = plot_box(xref, href, titles[plots], :black, label)
			end
	
			# DOT (112, 320)
			filespath = string("HYD_model\\output\\db_fb_", mesh_res[1], "pt_", times[plots], "s.jld2")
			data = @load filespath xc yc Qcpu timeout lx ly
			half = Int64(length(xc)/2)
			h = Qcpu[:, half, 1]	
			plt = plot_box!(plt, xc, h, :red, :dash, L"DOT\ PC\ 500k", 1, Val(2)) # :dash

			# filespath = string("HYD_model\\output\\db_fb_", mesh_res[2], "pt_", times[plots], "s.jld2")			
			# data = @load filespath xc yc Qcpu timeout lx ly
			# half = Int64(length(xc)/2)
			# h = Qcpu[:, half, 1]	
			# plt = plot_box!(plt, xc, h, :red, :dot, L"DOT\ 320\ pts", 1, Val(2))
	
			# HLLC (112, 320)
			filespath = string("HYD_model\\output\\db_HLLC_", mesh_res[1], "pt_", times[plots], "s.jld2")
			data = @load filespath xc yc Qcpu timeout lx ly
			half = Int64(length(xc)/2)
			h = Qcpu[:, half, 1]	
			plt = plot_box!(plt, xc, h, :blue, :dash, L"HLLC\ 500k", 1, Val(2)) # : dashdot

			# filespath = string("HYD_model\\output\\db_HLLC_", mesh_res[2], "pt_", times[plots], "s.jld2")
			# data = @load filespath xc yc Qcpu timeout lx ly
			# half = Int64(length(xc)/2)
			# h = Qcpu[:, half, 1]	
			# plt = plot_box!(plt, xc, h, :blue, :dot, L"HLLC\ 320\ pts", 4, Val(2))
			
			display(plt)
			savefig("images\\db_$(times[plots])_500k.pdf")

		end
	end

	filespath = string("plotting\\Reference_00.mat")
	data = matread(filespath)
	xref = [data["xsave"][i] for i ∈ 1:1024]
	href = [data["hplot"][i] for i ∈ 1:1024]
	plt = plot_box(xref, href, L"Initial\ Conditions", :black, label)
	display(plt)
	savefig("images\\db_IC.pdf")

	return 
end

@views function compute_L2()
	# Read Reference
	data = matread("plotting\\Reference_47.mat")
	xref = [data["xsave"][i] for i ∈ 1:1024]
	href = [data["hplot"][i] for i ∈ 1:1024]

	# Read sim
	folder = "HYD_model\\output\\"
	# folder = "DOT_GPU\\DOT2D_GPU\\output\\"
	meshes = [112, 224, 320, 704, 992]
	prefixes = ["fb", "mb", "HLLC"]
	prefix = prefixes[1]
	# names
	# db_fb_#pt.jld2		# DOT
	# db_mb_#pt.jld2		# DOT PC
	# db_HLLC_#pt.jld2		# HLLC

	data = @load string(folder, "db_$(prefix)_$(meshes[1])pt.jld2") xc yc Qcpu timeout lx ly
	half = Int64(length(xc)/2)
	xc10 = collect(xc)
	 h10 = Qcpu[:, half, 1]	

	data = @load string(folder, "db_$(prefix)_$(meshes[2])pt.jld2") xc yc Qcpu timeout lx ly
	half = Int64(length(xc)/2)
	xc50 = collect(xc)
	 h50 = Qcpu[:, half, 1]	

	data = @load string(folder, "db_$(prefix)_$(meshes[3])pt.jld2") xc yc Qcpu timeout lx ly
	half = Int64(length(xc)/2)
	xc100 = collect(xc)
	 h100 = Qcpu[:, half, 1]	

	data = @load string(folder, "db_$(prefix)_$(meshes[4])pt.jld2") xc yc Qcpu timeout lx ly
	half = Int64(length(xc)/2)
	xc500 = collect(xc)
	 h500 = Qcpu[:, half, 1]	

	data = @load string(folder, "db_$(prefix)_$(meshes[5])pt.jld2") xc yc Qcpu timeout lx ly
	half = Int64(length(xc)/2)
	xc1000 = collect(xc)
	 h1000 = Qcpu[:, half, 1]	

	if prefix == prefixes[1]
		@printf("Calculating DOT fixed bed\n")
	elseif prefix == prefixes[2]
		@printf("Calculating DOT PC fixed bed\n")
	elseif prefix == prefixes[3]
		@printf("Calculating HLLC fixed bed\n")
	end
	
	err10k = L2_error(xref, href, xc10, h10)
	err50k = L2_error(xref, href, xc50, h50)
	err100k = L2_error(xref, href, xc100, h100)
	err500k = L2_error(xref, href, xc500, h500)
	err1000k = L2_error(xref, href, xc1000, h1000)

	errvect = [err10k, err50k, err100k, err500k, err1000k]
	plt = plot(meshes.^2, errvect; xscale=:log10,
				color=:red, label=L"DOT",
				markershape=:circle, markersize=5, linewidth=2) 

	# Read sim
	folder = "HYD_model\\output\\"
	# folder = "DOT_GPU\\DOT2D_GPU\\output\\"
	meshes = [112, 224, 320, 704, 992]
	prefixes = ["fb", "mb", "HLLC"]
	prefix = prefixes[3]
	# names
	# db_fb_#pt.jld2		# DOT
	# db_mb_#pt.jld2		# DOT PC
	# db_HLLC_#pt.jld2		# HLLC

	data = @load string(folder, "db_$(prefix)_$(meshes[1])pt.jld2") xc yc Qcpu timeout lx ly
	half = Int64(length(xc)/2)
	xc10 = collect(xc)
	 h10 = Qcpu[:, half, 1]	

	data = @load string(folder, "db_$(prefix)_$(meshes[2])pt.jld2") xc yc Qcpu timeout lx ly
	half = Int64(length(xc)/2)
	xc50 = collect(xc)
	 h50 = Qcpu[:, half, 1]	

	data = @load string(folder, "db_$(prefix)_$(meshes[3])pt.jld2") xc yc Qcpu timeout lx ly
	half = Int64(length(xc)/2)
	xc100 = collect(xc)
	 h100 = Qcpu[:, half, 1]	

	data = @load string(folder, "db_$(prefix)_$(meshes[4])pt.jld2") xc yc Qcpu timeout lx ly
	half = Int64(length(xc)/2)
	xc500 = collect(xc)
	 h500 = Qcpu[:, half, 1]	

	data = @load string(folder, "db_$(prefix)_$(meshes[5])pt.jld2") xc yc Qcpu timeout lx ly
	half = Int64(length(xc)/2)
	xc1000 = collect(xc)
	 h1000 = Qcpu[:, half, 1]	

	if prefix == prefixes[1]
		@printf("Calculating DOT fixed bed\n")
	elseif prefix == prefixes[2]
		@printf("Calculating DOT PC fixed bed\n")
	elseif prefix == prefixes[3]
		@printf("Calculating HLLC fixed bed\n")
	end
	
	err10k = L2_error(xref, href, xc10, h10)
	err50k = L2_error(xref, href, xc50, h50)
	err100k = L2_error(xref, href, xc100, h100)
	err500k = L2_error(xref, href, xc500, h500)
	err1000k = L2_error(xref, href, xc1000, h1000)

	# @show err10k err50k err100k err500k err1000k
	errvect = [err10k, err50k, err100k, err500k, err1000k]
	plt = plot!(plt, meshes.^2, errvect, color=:blue, label=L"HLLC",
				xlabel=L"Mesh\ resolution", ylabel=L"L^2\ norm error",
				markershape=:diamond, markersize=5, linewidth=2)
	display(plot(plt, size=(600, 300), grid=true, xminortick=9, minorgrid=true))
	savefig("images\\L2_error.pdf")

	@infiltrate false

	return nothing 
end

function L2_error(x_ref, h_ref, x_sim, h_sim)
    # Interpola la soluzione simulata sui punti x della reference
    itp = linear_interpolation(x_sim, h_sim)
    
    # Valuta solo nei punti x_ref che cadono dentro il dominio di x_sim
    mask = x_ref .>= x_sim[1] .&& x_ref .<= x_sim[end]
    x_common = x_ref[mask]
    
    h_ref_common = h_ref[mask]
    h_sim_interp = itp.(x_common)
    
    num = sum((h_ref_common .- h_sim_interp).^2)
    den = sum(h_ref_common.^2)
    
    return sqrt(num / den)
end

function plot_idrogramma(; n_anni=10, seed=42)
    Random.seed!(seed)
    
    # Genera asse temporale in giorni
    n_giorni = n_anni * 365
    t_giorni = 0:n_giorni
    t_anni   = t_giorni ./ 365.0
    
    # Portata base con piccola variabilità
    Q_base    = 20.0
    Q_rumore  = 3.0 * randn(length(t_giorni))
    Q         = Q_base .+ Q_rumore
    
    # Aggiungi picchi di piena (circa 3-5 per anno)
    n_picchi = round(Int, n_anni * 2)
    for _ in 1:n_picchi
        t_picco    = rand(1:n_giorni)
        intensità  = rand(50:200)        # altezza picco
        durata     = rand(5:20)          # giorni di durata
        for dt in -durata:durata
            idx = t_picco + dt
            if 1 <= idx <= length(Q)
                Q[idx] += intensità * exp(-abs(dt) / (durata/3))
            end
        end
    end
    
    # Clip a zero
    Q = max.(Q, 0.0)

    width_mm = 160
	height_mm = 50
	dpi = 96

	px_t = round(Int, width_mm/25.4 * dpi)
	px_Q = round(Int, height_mm/25.4 * dpi)
    # Plot
    plt = plot(t_anni, Q;
        xlabel      = L"Time\ [years]",
        ylabel      = L"Q\ [m^3/s]",
        # title       = "Idrogramma",
        legend      = false,
        linewidth   = 0.8,
        color       = :steelblue,
        fillrange   = 0,
        fillalpha   = 0.2,
        fillcolor   = :steelblue,
        size        = (px_t, px_Q),
        dpi         = 300,
        tickfontsize    = 8,
        labelfontsize   = 10,
        # titlefontsize   = 10,
    )
	plt = hline!(plt, [150, 150], color=:red, linestyle=:dash)
	
	display(plot(plt, left_margin=2mm, bottom_margin=2.5mm))
    savefig("images\\hydrograph.pdf")
	return 
end

@inline q_formula_wide(d, Ks, iF) = Ks * d^(5/3) * iF^(1/2) # m^2/s

@inline Hyd_radius(B, d) = (B*d)/(2*d + B)
@inline Q_formula(B, d, Ks, iF) = B * d * Ks * Hyd_radius(B,d)^(2/3) * iF^(1/2)


@inline function friction(Q, nf)
	D 		= Q[1] - Q[4]
	qx 		= Q[2]; qy = Q[3]
	qabs 	= sqrt(qx*qx + qy*qy)

	_qabs 	= 1/qabs	
	Sfabs 	= qabs*qabs*nf*nf/(D*D*D*cbrt(D))
		
	Sfx 	= Sfabs * qx * _qabs
	Sfy 	= Sfabs * qy * _qabs

	return Sfx, Sfy
end

function define_IC()
	# Define target parameters
	θ_target 	= 0.045
	ds_target 	= 0.02	# 1 cm
	# β_target	= 14.0
	
	# Variables
	depth 		= 1.5 
	depthL		= 0.1
	depthR		= 7.0

	Manning 	= 0.025
	slope 		= 0.001

	Ds = ds_target * depth
	ly = 20.0    # [m]   # β_target * 2 * depth
	# lx = ly * 100

	qin = Q_formula(ly, depth, 1/Manning, slope)/ly	# [m^2/s]
	Q   = [depth, qin, 0.0, 0.0]
	Sfx, Sfy = friction(Q, Manning)
	θ  = depth * abs(Sfx) / (1.65 * Ds) # Sfy is always zero here
	it = 0
	while !isapprox(θ, θ_target; atol=1.e-4) || it == 100
		if θ > θ_target
			# Reduce depth
			depthR = depth			
		else
			depthL = depth
		end
		depth = 0.5*(depthL+depthR)
		qin = Q_formula(ly, depth, 1/Manning, slope)/ly
		Q = [depth, qin, 0.0, 0.0]
		Sfx, Sfy = friction(Q, Manning)
		θ  = depth * abs(Sfx) / (1.65 * Ds)
		it += 1
		# @show θ
	end

	@printf("Critical discharge: %.2f [m^3/s]", qin*ly)

	# ds = Ds/depth
	# β  = ly/(2*depth)
	# Fr = qin / (depth * sqrt(9.81 * depth))

	# @printf("θ target = %.2f, θ = %.2f\n", θ_target, θ)
	# @printf("ds target = %.2f, ds = %.2f\n", ds_target, ds)
	# @printf("β target = %.2f, β = %.2f\n", β_target, β)
	# @printf("Froude = %.4f\n", Fr)

	# @printf("\nThe parameters to use are: \n")
	# @printf("lx = %.1f, ly = %.2f\n", lx, ly)
	# @printf("slope = %.4f \ndepth = %.2f \nDs = %.3f \n", slope, depth, Ds)

	return nothing
end

function import_matrix()
	# Rows: mesh resolutions (10k, 50k, 100k, 500k, 1000k)
	# Cols: HLLC 2080Ti | DOT 2080Ti | DOT PC 2080Ti | HLLC 5090 | DOT 5090 | DOT PC 5090 | HLLC H100 | DOT H100 | DOT PC H100
	
	mesh_labels = ["10k", "50k", "100k", "500k", "1000k"]
	
	scheme_labels = [
	    L"HLLC\ GeForce\ RTX\ 2080Ti",
	    L"DOT\ GeForce\ RTX\ 2080Ti",
	    L"DOT\ PC\ GeForce\ RTX\ 2080Ti",
	    L"HLLC\ GeForce\ RTX\ 5090",
	    L"DOT\ GeForce\ RTX\ 5090",
	    L"DOT\ PC\ GeForce\ RTX\ 5090",
	    L"HLLC\ H100\ SXM",
	    L"DOT\ H100\ SXM",
	    L"DOT\ PC\ H100\ SXM",
	]
	
	speedup = [
	#  HLLC 2080   DOT 2080   DOTPC 2080   HLLC 5090   DOT 5090   DOTPC 5090   HLLC H100   DOT H100   DOTPC H100
	    107.0       137.5       11.7         38.5        357.3       37.0        137.6       160.5       137.6  ;  # 10k
	    211.0       304.8       93.5        164.7       1338.6      194.1        548.7       514.4       548.7  ;  # 50k
	    246.5       385.2      103.1        320.5       2460.3      262.5       1173.9      1173.9       850.0  ;  # 100k
	    369.9       479.9      129.4       1075.4       4362.6      287.0       3572.1      2879.5      1559.1  ;  # 500k
	    401.1       522.3      136.4        829.1       5052.9      399.4       4485.1      3387.1      1938.9  ;  # 1000k
	]
	return speedup, mesh_labels, scheme_labels
end

function get_performance_data()
    # Righe: 30k, 60k, 90k, 120k
    # Colonne: RTX 2080Ti, RTX 5090, H100 SXM

    times = [
        34543.2  381.9   245.9   80.4;
        105557.1 1060.9  435.3  135.8;
        171694.0 1703.0  583.6  178.2;
        259827.5 2510.3  863.6  229.4
    ]





	speedups = [
        90.5   140.5   429.6;
        99.5   242.5   777.3;
        100.8  294.2   963.5;
        103.5  300.9  1132.6
    ]

    return times, speedups
end

function plot_speedups_times()
	mesh = [30976, 65536, 92416, 123904] ./ 1000
	times, speedups = get_performance_data()

	plt1 = plot(mesh, times[:,1]./100; 
		label=L"Reference\ /100", 
		linestyle=:dot, linewidth=0.8, marker=:square, color=:darkgray 
	)
	plt1 = plot!(plt1, mesh, times[:, 2]; 
		xlabel=L"Mesh\ [k\ points]", ylabel=L"Time\ [s]", 
		label=L"GeForce\ RTX\ 2080Ti", 
		color=:black, marker=:diamond, linewidth=2.0
	)
	plt1 = plot!(plt1, mesh, times[:,3];
		label=L"GeForce\ RTX\ 5090",
		color=:blue, marker=:utriangle, linewidth=2.0
	)
	plt1 = plot!(plt1, mesh, times[:,4];
		label=L"H100\ SXM",
		color=:red, marker=:circle, linewidth=2.0
	)

	plt2 = plot(mesh, speedups[:, 1]; 
		xlabel=L"Mesh\ [k\ points]", ylabel=L"speed-up", 
		label=L"GeForce\ RTX\ 2080Ti", legend=false,
		color=:black, marker=:diamond, linewidth=2.0
	)
	plt2 = plot!(plt2, mesh, speedups[:,2];
		label=L"GeForce\ RTX\ 5090",
		color=:blue, marker=:utriangle, linewidth=2.0
	)
	plt2 = plot!(plt2, mesh, speedups[:,3];
		label=L"H100\ SXM",
		color=:red, marker=:circle, linewidth=2.0
	)

	display(plot(plt1, plt2; layout=(1,2), size=(800, 350), 
		bottom_margin=5mm, left_margin=5mm)
	)
	# savefig("images\\conicaldune_times_speedups.pdf")
	return nothing
end

function plot_speedups()
	speedup, mesh_labels, scheme_labels = import_matrix()
	mesh = [10, 50, 100, 500, 1000]
	plt = plot(mesh, speedup[:, 1]; label=scheme_labels[1], 
				xlabel = L"Mesh\ [k\ points]", ylabel=L"speed-up", 
				xscale=:log10, yscale=:log10, 
				legend=:bottomright, 
				# legend=:topleft,
				marker=:diamond, linestyle=:solid, linewidth=2
	)
	for i ∈ 2:9
		any(isequal.([2,5,8], i)) && (marker = :circle)
		any(isequal.([1,4,7], i)) && (marker = :diamond)
		any(isequal.([3,6,9], i)) && (marker = :utriangle)
		any(isequal.([2,3], i)) && (linestyle = :solid)
		any(isequal.([4,5,6], i)) && (linestyle = :dot)
		any(isequal.([7,8,9], i)) && (linestyle = :dash)
		plt = plot!(plt, mesh, speedup[:, i]; label=scheme_labels[i], marker=marker,
						linestyle=linestyle, linewidth=2)
	end
	display(plot(plt, size=(600, 500)))
	savefig("images\\spedups.pdf")
	return nothing
end

function compute_accuracy()
	file_path = string(pwd(), "\\DOT_GPU\\DOT2D_GPU\\output\\Xcd_RTX5090_176pt.jld2")
	@load file_path Qcpu xc yc lx ly time
	η1 = Qcpu[:,:,4]; xc1 = xc; yc1 = yc

	file_path = string(pwd(), "\\DOT_GPU\\DOT2D_GPU\\output\\Xcd_RTX5090_256pt.jld2")
	@load file_path Qcpu xc yc lx ly time
	η2 = Qcpu[:,:,4]; xc2 = xc; yc2 = yc

	file_path = string(pwd(), "\\DOT_GPU\\DOT2D_GPU\\output\\Xcd_RTX5090_304pt.jld2")
	@load file_path Qcpu xc yc lx ly time
	η3 = Qcpu[:,:,4]; xc3 = xc; yc3 = yc

	file_path = string(pwd(), "\\DOT_GPU\\DOT2D_GPU\\output\\Xcd_RTX5090_352pt.jld2")
	@load file_path Qcpu xc yc lx ly time
	η4 = Qcpu[:,:,4]; xc4 = xc; yc4 = yc

	# α1, a, b, c, d =
	α1, a = spread_angle(η1, xc1, yc1; x0 = 400, y0 = 500, y_section=750, threshold = 1.e-3)
	α2, a = spread_angle(η2, xc2, yc2; x0 = 400, y0 = 500, y_section=750, threshold = 1.e-3)	
	α3, a = spread_angle(η3, xc3, yc3; x0 = 400, y0 = 500, y_section=750, threshold = 1.e-3)	
	α4, a = spread_angle(η4, xc4, yc4; x0 = 400, y0 = 500, y_section=750, threshold = 1.e-3)

	# α1, a, b, c, d = compute_spread_angle_isolinea(η1, xc1, yc1; 
    #                                     x_peak_init=400.0, y_peak_init=500.0,
    #                                     half_width_fraction=0.5)
	# α2, a, b, c, d = compute_spread_angle_isolinea(η2, xc2, yc2; 
    #                                     x_peak_init=400.0, y_peak_init=500.0,
    #                                     half_width_fraction=0.5)
	# α3, a, b, c, d = compute_spread_angle_isolinea(η3, xc3, yc3; 
    #                                     x_peak_init=400.0, y_peak_init=500.0,
    #                                     half_width_fraction=0.5)
	# α4, a, b, c, d = compute_spread_angle_isolinea(η4, xc4, yc4; 
    #                                     x_peak_init=400.0, y_peak_init=500.0,
    #                                     half_width_fraction=0.5)

	@show maximum(η1) α1	
	@show maximum(η2) α2
	@show maximum(η3) α3
	@show maximum(η4) α4

	return nothing
end

# Include the needed functioins files:
include("plot_file.jl")
# include("plot_results.jl")

# simulation_time()

# post_plots()

# plot_circular_dambreak(; cycle=true)

# compute_L2()

# plot_idrogramma(;n_anni=30)
# define_IC()

# plot_speedups()
plot_speedups_times()

# compute_accuracy()

#=
Available sliceangles:
 	- 0:  along x
 	- 45
 	- 90: along y
=#
