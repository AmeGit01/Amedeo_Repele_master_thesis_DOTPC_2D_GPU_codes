module Params

	export myparameters
	export InputData

	struct myparameters
		gravit       			:: Float64
		Courant      			:: Float64
		A_Grass 			 	:: Float64				# Grass coefficient
		m_Grass					:: Int64				# Grass exponent
		A_MeyerPeterMuller	 	:: Float64				# Meyer-Peter & Müller coefficient
		m_MeyerPeterMuller	 	:: Float64				# Meyer-Peter & Müller exponent
		Critical_shields   		:: Float64				# Critical Shields parameter
		A_EngelundHansen  		:: Float64				# Engelund & Hansen coefficient
		m_EngelundHansen  		:: Float64				# Engelund & Hansen exponent
		MedianGrainSize 		:: Float64				# median grain size [m]
		WaterSpecificWeight		:: Float64				# ρw [kg/m^3]
		SedimentSpecificWeight	:: Float64				# ρs [kg/m^3]
		ReducedSedimentWeight	:: Float64				# Reduced sediment specific weight: Δ = (ρs - ρw)/ρw
		_ΔDs					:: Float64				# precomputed value
		sqrtgΔDscuboverPorosity	:: Float64				# precomputed value
		Manning					:: Float64				# Manning coefficient for friction
		rcoefficient			:: Float64				# ∈ [0.3, 0.6], empirycal parameter
		xdimension   			:: Float64
		ydimension   			:: Float64
		xspacing	  			:: Float64
		yspacing	  			:: Float64
		xpoints      			:: Int64
		ypoints      			:: Int64
		un						:: Float64				# 1/9
		ucq						:: Float64				# 1/54
		ut						:: Float64				# 1/3
		rqtm					:: Float64				# sqrt(3)/2
		st						:: Float64				# 7/3	
	end

	struct InputData
		testcase                :: String 
		transport_closure       :: String 
		output_file_IC			:: String
		output_file				:: String
		checkpoints_folder		:: String
		checkpoints_folder_IC	:: String
		do_checks               :: Bool   
		do_saves                :: Bool   
		do_save_checkpoints		:: Bool
		do_save_checkpoints_IC	:: Bool
		include_friction        :: Bool
		include_local_slopes    :: Bool
		lx                      :: Float64 
		ly                      :: Float64 
		timeout                 :: Float64 
		A_Grass                 :: Float64 
		A_MeyerPeterMuller      :: Float64
		A_EngelundHansen        :: Float64 
		Manning                 :: Float64 
		water_density           :: Float64 
		sediment_density        :: Float64 
		median_grain_size       :: Float64 
		bed_porosity            :: Float64 
		radius                  :: Float64 
		depth_max               :: Float64 
		depth_min               :: Float64 
		depth_single_value      :: Float64 
		qin                     :: Float64 
		bottom_level            :: Float64 
		step1                   :: Float64 
		step2                   :: Float64 
		step3                   :: Float64 
		step4                   :: Float64 
		x_slope                 :: Float64 
		y_slope                 :: Float64 
		nx                      :: Int64
		ny                      :: Int64
		cfl                     :: Float64
		max_iters               :: Int64
		threads_x               :: Int64
		threads_y               :: Int64
		Gauss_Points			:: Int64 
		nvis_convergence		:: Int64
		nvis_simulation			:: Int64
	end
end