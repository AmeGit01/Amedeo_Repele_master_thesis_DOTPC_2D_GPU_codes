"""
	This kernel evaluates numerical fluctuations for x direction, arguments are:
		- DL 			size(nx-1, ny, 4) 		-> 		CuArray, updated during the process, left fluctuation
		- DR 			size(nx-1, ny, 4)		-> 		CuArray, updated during the process, right fluctuation
		- Q				size(nx, ny, 4)			-> 		CuArray, input, state variables
		- sgp			size(ngp)				-> 		CuArray, input, Gauss points
		- wgp			size(ngp)				-> 		CuArray, input, Gauss weights
		- local_slopes	size(nx, ny, 2)			-> 		CuArray, input, locally evaluated slopes
		- p				struct					-> 		Struct, input, parameters of the problem
		- ::Val{3}		Val()					->		Val, input, defines the method to be used, 3: transport derivatives computed numerically
"""
function x_flux!(DL, DR, Q, sgp, wgp, local_slopes, p, ::Val{3})
    gravit = p.gravit
    nx     = p.xpoints
    ny     = p.ypoints
    ngp    = length(sgp)

	# Shared memory: tile di (blockDim.x + 1) * blockDIm().y punti × 4 componenti
    tile = CUDA.CuDynamicSharedArray(Float64, (blockDim().x + 1, blockDim().y, 4))
	tx = threadIdx().x; 
	ty = threadIdx().y; 
	i  = (blockIdx().x - 1) * blockDim().x + tx
	j  = (blockIdx().y - 1) * blockDim().y + ty
	# Fase 1: caricamento cooperativo del tile (tutti i thread del blocco)
	# ogni thread carica la sua colonna i, il thread Bx carica anche i+1
	@inbounds if (i ≤ nx && j ≤ ny)
		for k = 1:4
			tile[tx, ty, k] = Q[i, j, k]
		end
		# il primo thread del blocco carica anche il bordo destro
		if tx == blockDim().x && i < nx && j ≤ ny
			for k = 1:4
				tile[tx+1, ty, k] = Q[i+1, j, k]
			end
		end
	end
	sync_threads()   # barriera: tutti hanno scritto in shared memory


    if (i < nx && j ≤ ny)
        # Read from global memory directly (no shared memory tile)
		Hlij  = tile[tx, ty, 1]
		qxlij = tile[tx, ty, 2]
		qylij = tile[tx, ty, 3]
		ηlij  = tile[tx, ty, 4]
		dHij  = tile[tx+1, ty, 1] - Hlij
		dqxij = tile[tx+1, ty, 2] - qxlij
		dqyij = tile[tx+1, ty, 3] - qylij
		dηij  = tile[tx+1, ty, 4] - ηlij

        ls1 = local_slopes[i, j, 1]
        ls2 = local_slopes[i, j, 2]
		
        accDL1 = 0.0; accDL2 = 0.0; accDL3 = 0.0; accDL4 = 0.0
        accDR1 = 0.0; accDR2 = 0.0; accDR3 = 0.0; accDR4 = 0.0

        for igp ∈ 1:ngp
            s = sgp[igp]
            Hgpij  = muladd(s,  dHij,  Hlij)
            ηgpij  = muladd(s,  dηij,  ηlij)
            qxgpij = muladd(s, dqxij, qxlij)
            qygpij = muladd(s, dqyij, qylij)

			Dgpij  = Hgpij - ηgpij
            _Dgpij = 1.0/Dgpij
            c2gpij = gravit*Dgpij
            ugpij  = qxgpij * _Dgpij
            vgpij  = qygpij * _Dgpij
            ugpij2 = ugpij * ugpij
            uvgpij = ugpij * vgpij

            ∂qsx∂Hgpij, ∂qsx∂qxgpij, ∂qsx∂qygpij = finite_derivatives_qsx(Dgpij, qxgpij, qygpij, ls1, ls2, p)

            # Ax*dps (inline, no SMatrix)
            resAx1 = muladd(∂qsx∂Hgpij, dHij - dηij, muladd(1.0 + ∂qsx∂qxgpij, dqxij, ∂qsx∂qygpij * dqyij))
            resAx2 = muladd(c2gpij - ugpij2, dHij, muladd(2.0 * ugpij, dqxij, ugpij2 * dηij))
            resAx3 = muladd(-uvgpij, dHij, muladd(vgpij, dqxij, muladd(ugpij, dqyij, uvgpij * dηij)))
            resAx4 = resAx1 - dqxij

            λ1, λ2, λ3 = x_eigenvalues(Dgpij, ugpij, vgpij, c2gpij, ugpij2, ∂qsx∂Hgpij, ∂qsx∂qxgpij, ∂qsx∂qygpij, p)
            den = ∂qsx∂Hgpij + (1.0 + ∂qsx∂qxgpij)*ugpij + vgpij*∂qsx∂qygpij

            if abs(den) ≤ 1.e-12
                resAxabs1, resAxabs2, resAxabs3, resAxabs4 =
                    Axabsnodematvec(vgpij, c2gpij, λ1, λ2, λ3, dHij, dqxij, dηij)
            else
                resAxabs1, resAxabs2, resAxabs3, resAxabs4 =
                    Axabsmatvec(ugpij, vgpij, c2gpij, λ1, λ2, λ3,
                                ∂qsx∂Hgpij, ∂qsx∂qxgpij, ∂qsx∂qygpij, den,
                                dHij, dqxij, dqyij, dηij)
            end

            w = 0.5*wgp[igp]
            accDL1 = muladd(w, resAx1 - resAxabs1, accDL1)
            accDL2 = muladd(w, resAx2 - resAxabs2, accDL2)
            accDL3 = muladd(w, resAx3 - resAxabs3, accDL3)
            accDL4 = muladd(w, resAx4 - resAxabs4, accDL4)
            accDR1 = muladd(w, resAx1 + resAxabs1, accDR1)
            accDR2 = muladd(w, resAx2 + resAxabs2, accDR2)
            accDR3 = muladd(w, resAx3 + resAxabs3, accDR3)
            accDR4 = muladd(w, resAx4 + resAxabs4, accDR4)
        end

        DL[i, j, 1] = accDL1; DL[i, j, 2] = accDL2
        DL[i, j, 3] = accDL3; DL[i, j, 4] = accDL4
        DR[i, j, 1] = accDR1; DR[i, j, 2] = accDR2
        DR[i, j, 3] = accDR3; DR[i, j, 4] = accDR4
    end
    return nothing
end

"""
	This kernel evaluates numerical fluctuations for y direction, arguments are:
		- DL 			size(nx, ny-1, 4) 		-> 		CuArray, updated during the process, bottom fluctuation
		- DR 			size(nx, ny-1, 4)		-> 		CuArray, updated during the process, top fluctuation
		- Q				size(nx, ny, 4)			-> 		CuArray, input, state variables
		- sgp			size(ngp)				-> 		CuArray, input, Gauss points
		- wgp			size(ngp)				-> 		CuArray, input, Gauss weights
		- local_slopes	size(nx, ny, 2)			-> 		CuArray, input, locally evaluated slopes
		- p				struct					-> 		Struct, input, parameters of the problem
		- ::Val{3}		Val()					->		Val, input, defines the method to be used, 3: transport derivatives computed numerically
"""
function y_flux!(DL, DR, Q, sgp, wgp, local_slopes, p, ::Val{3})
    gravit = p.gravit
    nx     = p.xpoints
    ny     = p.ypoints
    ngp    = length(sgp)

	tile = CUDA.CuDynamicSharedArray(Float64, (blockDim().x, blockDim().y + 1, 4))
	tx = threadIdx().x
	ty = threadIdx().y
	i  = (blockIdx().x - 1) * blockDim().x + tx
	j  = (blockIdx().y - 1) * blockDim().y + ty
	# Fase 1: caricamento cooperativo del tile (tutti i thread del blocco)
	# ogni thread carica la sua colonna i, il thread Bx carica anche i+1
	@inbounds if (i ≤ nx && j ≤ ny)
		for k = 1:4
			tile[tx, ty, k] = Q[i, j, k]
		end
		# il primo thread del blocco carica anche il bordo destro
		if ty == blockDim().y && i ≤ nx && j < ny
			for k = 1:4
				tile[tx, ty+1, k] = Q[i, j+1, k]
			end
		end
	end
	sync_threads()   # barriera: tutti hanno scritto in shared memory

    if (i ≤ nx && j < ny)
        # Read from global memory directly (no shared memory tile)
		Hbij  = tile[tx, ty, 1]
		qxbij = tile[tx, ty, 2]
		qybij = tile[tx, ty, 3]
		ηbij  = tile[tx, ty, 4]
        dHij  = tile[tx, ty+1, 1] - Hbij
        dqxij = tile[tx, ty+1, 2] - qxbij
        dqyij = tile[tx, ty+1, 3] - qybij
        dηij  = tile[tx, ty+1, 4] - ηbij

        ls1 = local_slopes[i, j, 1]
        ls2 = local_slopes[i, j, 2]

        accDL1 = 0.0; accDL2 = 0.0; accDL3 = 0.0; accDL4 = 0.0
        accDR1 = 0.0; accDR2 = 0.0; accDR3 = 0.0; accDR4 = 0.0

        for igp ∈ 1:ngp
            s = sgp[igp]
            Hgpij  = muladd(s,  dHij,  Hbij)
            qxgpij = muladd(s, dqxij, qxbij)
            qygpij = muladd(s, dqyij, qybij)
            ηgpij  = muladd(s,  dηij,  ηbij)

            Dgpij  = Hgpij - ηgpij
            _Dgpij = 1.0/Dgpij
            c2gpij = gravit*Dgpij
            ugpij  = qxgpij * _Dgpij
            vgpij  = qygpij * _Dgpij
            vgpij2 = vgpij * vgpij
            uvgpij = ugpij * vgpij

            ∂qsy∂Hgpij, ∂qsy∂qxgpij, ∂qsy∂qygpij = finite_derivatives_qsy(Dgpij, qxgpij, qygpij, ls1, ls2, p)

            # Ay*dps (inline, no SMatrix)
            resAy1 = muladd(∂qsy∂Hgpij, dHij - dηij, muladd(∂qsy∂qxgpij, dqxij, (1.0 + ∂qsy∂qygpij) * dqyij))
            resAy2 = muladd(-uvgpij, dHij, muladd(vgpij, dqxij, muladd(ugpij, dqyij, uvgpij * dηij)))
            resAy3 = muladd(c2gpij - vgpij2, dHij, muladd(2.0 * vgpij, dqyij, vgpij2 * dηij))
            resAy4 = resAy1 - dqyij

            λ1, λ2, λ3 = y_eigenvalues(Dgpij, ugpij, vgpij, c2gpij, vgpij2, ∂qsy∂Hgpij, ∂qsy∂qxgpij, ∂qsy∂qygpij, p)
            den = ∂qsy∂Hgpij + ∂qsy∂qxgpij*ugpij + vgpij*(1.0 + ∂qsy∂qygpij)

            if abs(den) ≤ 1.e-12
                resAyabs1, resAyabs2, resAyabs3, resAyabs4 =
                    Ayabsnodematvec(ugpij, c2gpij, λ1, λ2, λ3, dHij, dqyij, dηij)
            else
                resAyabs1, resAyabs2, resAyabs3, resAyabs4 =
                    Ayabsmatvec(ugpij, vgpij, c2gpij, λ1, λ2, λ3,
                                ∂qsy∂Hgpij, ∂qsy∂qxgpij, ∂qsy∂qygpij, den,
                                dHij, dqxij, dqyij, dηij)
            end

            w = 0.5*wgp[igp]
            accDL1 = muladd(w, resAy1 - resAyabs1, accDL1)
            accDL2 = muladd(w, resAy2 - resAyabs2, accDL2)
            accDL3 = muladd(w, resAy3 - resAyabs3, accDL3)
            accDL4 = muladd(w, resAy4 - resAyabs4, accDL4)
            accDR1 = muladd(w, resAy1 + resAyabs1, accDR1)
            accDR2 = muladd(w, resAy2 + resAyabs2, accDR2)
            accDR3 = muladd(w, resAy3 + resAyabs3, accDR3)
            accDR4 = muladd(w, resAy4 + resAyabs4, accDR4)
        end

        DL[i, j, 1] = accDL1; DL[i, j, 2] = accDL2
        DL[i, j, 3] = accDL3; DL[i, j, 4] = accDL4
        DR[i, j, 1] = accDR1; DR[i, j, 2] = accDR2
        DR[i, j, 3] = accDR3; DR[i, j, 4] = accDR4
    end
    return nothing
end

"""
	This kernel evaluates numerical fluctuations for x direction, arguments are:
		- DL 			size(nx-1, ny, 4) 		-> 		CuArray, updated during the process, left fluctuation
		- DR 			size(nx-1, ny, 4)		-> 		CuArray, updated during the process, right fluctuation
		- Q				size(nx, ny, 4)			-> 		CuArray, input, state variables
		- sgp			size(ngp)				-> 		CuArray, input, Gauss points
		- wgp			size(ngp)				-> 		CuArray, input, Gauss weights
		- local_slopes	size(nx, ny, 2)			-> 		CuArray, input, locally evaluated slopes
		- p				struct					-> 		Struct, input, parameters of the problem
		- ::Val{4}		Val()					->		Val, input, defines the method to be used, 4: transport derivatives computed analytically
"""
function x_flux!(DL, DR, Q, sgp, wgp, local_slopes, p, ::Val{4})
    gravit = p.gravit
    nx     = p.xpoints
    ny     = p.ypoints
    ngp    = length(sgp)

	# Shared memory: tile di (blockDim.x + 1) * blockDIm().y punti × 4 componenti
    tile = CUDA.CuDynamicSharedArray(Float64, (blockDim().x + 1, blockDim().y, 4))
	tx = threadIdx().x; 
	ty = threadIdx().y; 
	i  = (blockIdx().x - 1) * blockDim().x + tx
	j  = (blockIdx().y - 1) * blockDim().y + ty
	# Fase 1: caricamento cooperativo del tile (tutti i thread del blocco)
	# ogni thread carica la sua colonna i, il thread Bx carica anche i+1
	@inbounds if (i ≤ nx && j ≤ ny)
		for k = 1:4
			tile[tx, ty, k] = Q[i, j, k]
		end
		# il primo thread del blocco carica anche il bordo destro
		if tx == blockDim().x && i < nx && j ≤ ny
			for k = 1:4
				tile[tx+1, ty, k] = Q[i+1, j, k]
			end
		end
	end
	sync_threads()   # barriera: tutti hanno scritto in shared memory


    @inbounds if (i < nx && j ≤ ny)
        # Read from global memory directly (no shared memory tile)
		Hlij  = tile[tx, ty, 1]
		qxlij = tile[tx, ty, 2]
		qylij = tile[tx, ty, 3]
		ηlij  = tile[tx, ty, 4]
		dHij  = tile[tx+1, ty, 1] - Hlij
		dqxij = tile[tx+1, ty, 2] - qxlij
		dqyij = tile[tx+1, ty, 3] - qylij
		dηij  = tile[tx+1, ty, 4] - ηlij

        ls1 = local_slopes[i, j, 1]
        ls2 = local_slopes[i, j, 2]
		
        accDL1 = 0.0; accDL2 = 0.0; accDL3 = 0.0; accDL4 = 0.0
        accDR1 = 0.0; accDR2 = 0.0; accDR3 = 0.0; accDR4 = 0.0

        for igp ∈ 1:ngp
            s = sgp[igp]
            Hgpij  = muladd(s,  dHij,  Hlij)
            ηgpij  = muladd(s,  dηij,  ηlij)
            qxgpij = muladd(s, dqxij, qxlij)
            qygpij = muladd(s, dqyij, qylij)

			Dgpij  = Hgpij - ηgpij
            _Dgpij = 1.0/Dgpij
            c2gpij = gravit*Dgpij
            ugpij  = qxgpij * _Dgpij
            vgpij  = qygpij * _Dgpij
            ugpij2 = ugpij * ugpij
            uvgpij = ugpij * vgpij

			# ∂qsx∂Hgpij, ∂qsx∂qxgpij, ∂qsx∂qygpij = finite_derivatives_qsx(Dgpij, qxgpij, qygpij, ls1, ls2, p)

			∂qsx∂Hgpij, ∂qsx∂qxgpij, ∂qsx∂qygpij = derivatives_qsx(Dgpij, qxgpij, qygpij, ls1, ls2, p)

            # Ax*dps (inline, no SMatrix)
            resAx1 = muladd(∂qsx∂Hgpij, dHij - dηij, muladd(1.0 + ∂qsx∂qxgpij, dqxij, ∂qsx∂qygpij * dqyij))
            resAx2 = muladd(c2gpij - ugpij2, dHij, muladd(2.0 * ugpij, dqxij, ugpij2 * dηij))
            resAx3 = muladd(-uvgpij, dHij, muladd(vgpij, dqxij, muladd(ugpij, dqyij, uvgpij * dηij)))
            resAx4 = resAx1 - dqxij

            λ1, λ2, λ3 = x_eigenvalues(Dgpij, ugpij, vgpij, c2gpij, ugpij2, ∂qsx∂Hgpij, ∂qsx∂qxgpij, ∂qsx∂qygpij, p)
            den = ∂qsx∂Hgpij + (1.0 + ∂qsx∂qxgpij)*ugpij + vgpij*∂qsx∂qygpij

            if abs(den) ≤ 1.e-12
                resAxabs1, resAxabs2, resAxabs3, resAxabs4 =
                    Axabsnodematvec(vgpij, c2gpij, λ1, λ2, λ3, dHij, dqxij, dηij)
            else
                resAxabs1, resAxabs2, resAxabs3, resAxabs4 =
                    Axabsmatvec(ugpij, vgpij, c2gpij, λ1, λ2, λ3,
                                ∂qsx∂Hgpij, ∂qsx∂qxgpij, ∂qsx∂qygpij, den,
                                dHij, dqxij, dqyij, dηij)
            end

            w = 0.5*wgp[igp]
            accDL1 = muladd(w, resAx1 - resAxabs1, accDL1)
            accDL2 = muladd(w, resAx2 - resAxabs2, accDL2)
            accDL3 = muladd(w, resAx3 - resAxabs3, accDL3)
            accDL4 = muladd(w, resAx4 - resAxabs4, accDL4)
            accDR1 = muladd(w, resAx1 + resAxabs1, accDR1)
            accDR2 = muladd(w, resAx2 + resAxabs2, accDR2)
            accDR3 = muladd(w, resAx3 + resAxabs3, accDR3)
            accDR4 = muladd(w, resAx4 + resAxabs4, accDR4)
        end

        DL[i, j, 1] = accDL1; DL[i, j, 2] = accDL2
        DL[i, j, 3] = accDL3; DL[i, j, 4] = accDL4
        DR[i, j, 1] = accDR1; DR[i, j, 2] = accDR2
        DR[i, j, 3] = accDR3; DR[i, j, 4] = accDR4
    end
    return nothing
end

"""
	This kernel evaluates numerical fluctuations for y direction, arguments are:
		- DL 			size(nx, ny-1, 4) 		-> 		CuArray, updated during the process, bottom fluctuation
		- DR 			size(nx, ny-1, 4)		-> 		CuArray, updated during the process, top fluctuation
		- Q				size(nx, ny, 4)			-> 		CuArray, input, state variables
		- sgp			size(ngp)				-> 		CuArray, input, Gauss points
		- wgp			size(ngp)				-> 		CuArray, input, Gauss weights
		- local_slopes	size(nx, ny, 2)			-> 		CuArray, input, locally evaluated slopes
		- p				struct					-> 		Struct, input, parameters of the problem
		- ::Val{4}		Val()					->		Val, input, defines the method to be used, 4: transport derivatives computed analytically
"""
function y_flux!(DL, DR, Q, sgp, wgp, local_slopes, p, ::Val{4})
    gravit = p.gravit
    nx     = p.xpoints
    ny     = p.ypoints
    ngp    = length(sgp)

	tile = CUDA.CuDynamicSharedArray(Float64, (blockDim().x, blockDim().y + 1, 4))
	tx = threadIdx().x
	ty = threadIdx().y
	i  = (blockIdx().x - 1) * blockDim().x + tx
	j  = (blockIdx().y - 1) * blockDim().y + ty
	# Fase 1: caricamento cooperativo del tile (tutti i thread del blocco)
	# ogni thread carica la sua colonna i, il thread Bx carica anche i+1
	@inbounds if (i ≤ nx && j ≤ ny)
		for k = 1:4
			tile[tx, ty, k] = Q[i, j, k]
		end
		# il primo thread del blocco carica anche il bordo destro
		if ty == blockDim().y && i ≤ nx && j < ny
			for k = 1:4
				tile[tx, ty+1, k] = Q[i, j+1, k]
			end
		end
	end
	sync_threads()   # barriera: tutti hanno scritto in shared memory

    @inbounds if (i ≤ nx && j < ny)
        # Read from global memory directly (no shared memory tile)
		Hbij  = tile[tx, ty, 1]
		qxbij = tile[tx, ty, 2]
		qybij = tile[tx, ty, 3]
		ηbij  = tile[tx, ty, 4]
        dHij  = tile[tx, ty+1, 1] - Hbij
        dqxij = tile[tx, ty+1, 2] - qxbij
        dqyij = tile[tx, ty+1, 3] - qybij
        dηij  = tile[tx, ty+1, 4] - ηbij

        ls1 = local_slopes[i, j, 1]
        ls2 = local_slopes[i, j, 2]

        accDL1 = 0.0; accDL2 = 0.0; accDL3 = 0.0; accDL4 = 0.0
        accDR1 = 0.0; accDR2 = 0.0; accDR3 = 0.0; accDR4 = 0.0

        for igp ∈ 1:ngp
            s = sgp[igp]
            Hgpij  = muladd(s,  dHij,  Hbij)
            qxgpij = muladd(s, dqxij, qxbij)
            qygpij = muladd(s, dqyij, qybij)
            ηgpij  = muladd(s,  dηij,  ηbij)

            Dgpij  = Hgpij - ηgpij
            _Dgpij = 1.0/Dgpij
            c2gpij = gravit*Dgpij
            ugpij  = qxgpij * _Dgpij
            vgpij  = qygpij * _Dgpij
            vgpij2 = vgpij * vgpij
            uvgpij = ugpij * vgpij

            # ∂qsy∂Hgpij, ∂qsy∂qxgpij, ∂qsy∂qygpij = finite_derivatives_qsy(Dgpij, qxgpij, qygpij, ls1, ls2, p)

			∂qsy∂Hgpij, ∂qsy∂qxgpij, ∂qsy∂qygpij = derivatives_qsy(Dgpij, qxgpij, qygpij, ls1, ls2, p)

            # Ay*dps (inline, no SMatrix)
            resAy1 = muladd(∂qsy∂Hgpij, dHij - dηij, muladd(∂qsy∂qxgpij, dqxij, (1.0 + ∂qsy∂qygpij) * dqyij))
            resAy2 = muladd(-uvgpij, dHij, muladd(vgpij, dqxij, muladd(ugpij, dqyij, uvgpij * dηij)))
            resAy3 = muladd(c2gpij - vgpij2, dHij, muladd(2.0 * vgpij, dqyij, vgpij2 * dηij))
            resAy4 = resAy1 - dqyij

            λ1, λ2, λ3 = y_eigenvalues(Dgpij, ugpij, vgpij, c2gpij, vgpij2, ∂qsy∂Hgpij, ∂qsy∂qxgpij, ∂qsy∂qygpij, p)
            den = ∂qsy∂Hgpij + ∂qsy∂qxgpij*ugpij + vgpij*(1.0 + ∂qsy∂qygpij)

            if abs(den) ≤ 1.e-12
                resAyabs1, resAyabs2, resAyabs3, resAyabs4 =
                    Ayabsnodematvec(ugpij, c2gpij, λ1, λ2, λ3, dHij, dqyij, dηij)
            else
                resAyabs1, resAyabs2, resAyabs3, resAyabs4 =
                    Ayabsmatvec(ugpij, vgpij, c2gpij, λ1, λ2, λ3,
                                ∂qsy∂Hgpij, ∂qsy∂qxgpij, ∂qsy∂qygpij, den,
                                dHij, dqxij, dqyij, dηij)
            end

            w = 0.5*wgp[igp]
            accDL1 = muladd(w, resAy1 - resAyabs1, accDL1)
            accDL2 = muladd(w, resAy2 - resAyabs2, accDL2)
            accDL3 = muladd(w, resAy3 - resAyabs3, accDL3)
            accDL4 = muladd(w, resAy4 - resAyabs4, accDL4)
            accDR1 = muladd(w, resAy1 + resAyabs1, accDR1)
            accDR2 = muladd(w, resAy2 + resAyabs2, accDR2)
            accDR3 = muladd(w, resAy3 + resAyabs3, accDR3)
            accDR4 = muladd(w, resAy4 + resAyabs4, accDR4)
        end

        DL[i, j, 1] = accDL1; DL[i, j, 2] = accDL2
        DL[i, j, 3] = accDL3; DL[i, j, 4] = accDL4
        DR[i, j, 1] = accDR1; DR[i, j, 2] = accDR2
        DR[i, j, 3] = accDR3; DR[i, j, 4] = accDR4
    end
    return nothing
end

"""
	Function used to call the transport formulas for x direction and compute the derivatives numerically using finite differences
	arguments (all of them are scalars):
		- D 	water depth
		- qx 	x discharge
		- qy 	y discharge
		- ls1	local slope along x
		- ls2 	local slope along y
		- p		parameters (struct)
	returns: ∂qsx/∂H, ∂qsx/∂qx, ∂qsx/∂qy
"""
@inline function finite_derivatives_qsx(D, qx, qy, ls1, ls2, p)
    # ε = 1.e-6
    _2ε = 1.0/(2.e-6)
    # Calcola i 6 punti necessari (D±ε, qx±ε, qy±ε)
    # con una struttura che riusa i calcoli comuni
    qxDp = qsxfun(D+1.e-6, qx,   qy,   ls1, ls2, p)
    qxDm = qsxfun(D-1.e-6, qx,   qy,   ls1, ls2, p)
    qxQxp = qsxfun(D,  qx+1.e-6, qy,   ls1, ls2, p)
    qxQxm = qsxfun(D,  qx-1.e-6, qy,   ls1, ls2, p)
    qxQyp = qsxfun(D,  qx,   qy+1.e-6, ls1, ls2, p)
    qxQym = qsxfun(D,  qx,   qy-1.e-6, ls1, ls2, p)
    ∂H  = (qxDp  - qxDm)  * _2ε
    ∂qx = (qxQxp - qxQxm) * _2ε
    ∂qy = (qxQyp - qxQym) * _2ε
    return ∂H::Float64, ∂qx::Float64, ∂qy::Float64
end

"""
	Function used to call the transport formulas for y direction and compute the derivatives numerically using finite differences
	arguments (all of them are scalars):
		- D 	water depth
		- qx 	x discharge
		- qy 	y discharge
		- ls1	local slope along x
		- ls2 	local slope along y
		- p		parameters (struct)
	returns: ∂qsy/∂H, ∂qsy/∂qx, ∂qsy/∂qy
"""
@inline function finite_derivatives_qsy(D, qx, qy, ls1, ls2, p)
    # ε = 1.e-6
    _2ε = 1.0/(2.e-6)
    # Calcola i 6 punti necessari (D±ε, qx±ε, qy±ε)
    # con una struttura che riusa i calcoli comuni
    qyDp  = qsyfun(D+1.e-6, qx,   qy,  ls1, ls2, p)
    qyDm  = qsyfun(D-1.e-6, qx,   qy,  ls1, ls2, p)
    qyQxp = qsyfun(D,  qx+1.e-6, qy,   ls1, ls2, p)
    qyQxm = qsyfun(D,  qx-1.e-6, qy,   ls1, ls2, p)
    qyQyp = qsyfun(D,  qx,   qy+1.e-6, ls1, ls2, p)
    qyQym = qsyfun(D,  qx,   qy-1.e-6, ls1, ls2, p)
    ∂H  = (qyDp  - qyDm)  * _2ε
    ∂qx = (qyQxp - qyQxm) * _2ε
    ∂qy = (qyQyp - qyQym) * _2ε
    return ∂H::Float64, ∂qx::Float64, ∂qy::Float64
end

"""
	Function computing the eigenvalues for x direction (u excluded, it is known).
	arguments:
		- D			water depth
		- u			x velocity
		- v			y velocity
		- c2		c squared (gravity*D)
		- u2		u squared
		- ∂qsx∂H	∂qsx/∂H 
		- ∂qsx∂qx	∂qsx/∂qx
		- ∂qsx∂qy	∂qsx/∂qy
		- p			parameters
	returns: λx2, λx3, λx4
"""
@inline function x_eigenvalues(D, u, v, c2, u2, ∂qsx∂H, ∂qsx∂qx, ∂qsx∂qy, p)
	# Initialize coefficients of the cubic equation to be solved
	# a3 λ3^3 + a2 λ3^2 + a1 λ3 + a0 = 0
	# a3 = 1.0 
    a2 = -2.0 * u
    a1 = u2 - c2 * (1.0 + ∂qsx∂qx)
    tmp = muladd(v, ∂qsx∂qy, ∂qsx∂H)   # v*∂qsx∂qy + ∂qsx∂H
    a0  = -c2 * tmp

	return cubic_roots(a2, a1, a0, p)
end 

"""
	Function computing the eigenvalues for y direction (v excluded, it is known).
	arguments:
		- D			water depth
		- u			x velocity
		- v			y velocity
		- c2		c squared (gravity*D)
		- v2		v squared
		- ∂qsy∂H	∂qsy/∂H 
		- ∂qsy∂qx	∂qsy/∂qx
		- ∂qsy∂qy	∂qsy/∂qy
		- p			parameters
	returns: λy2, λy3, λy4
"""
@inline function y_eigenvalues(D, u, v, c2, v2, ∂qsy∂H, ∂qsy∂qx, ∂qsy∂qy, p)
	gravit  = p.gravit

	# Initialize coefficients of the cubic equation to be solved
	# a3 λ3^3 + a2 λ3^2 + a1 λ3 + a0 = 0
	# a3 = 1.0
	a2 = -2.0 * v 
	a1 = v2 - c2 * (1.0 + ∂qsy∂qy)
	tmp = muladd(u, ∂qsy∂qx, ∂qsy∂H)   # u*∂qsy∂qx + ∂qsy∂H
	a0 = -c2 * tmp

	return cubic_roots(a2, a1, a0, p)
end

"""
	Kernel computing the maximum eigevalues for each grid point for both x and y directions.
	arguments:
		- λx_out		size(1, 1)				-> 		CuArray, updated within the kernel, maximum eigenvalue along x
		- λy_out		size(1, 1)				-> 		CuArray, updated within the kernel, maximum eigenvalue along y
		- Q				size(nx, ny, 4)			-> 		CuArray, input, state variables
		- p 			struct					-> 		struct, parameters
"""
function compute_max_Λ!(λx_out, λy_out, Q, p)
    # Shared memory: prima metà → Λx locale, seconda metà → Λy locale
    shmem = @cuDynamicSharedMem(Float64, 2 * blockDim().x)
    tid   = threadIdx().x
    nx    = size(Q, 1)
    ntot  = nx * size(Q, 2)

    shmem[tid]              = Float64(-Inf)
    shmem[tid + blockDim().x] = Float64(-Inf)

    # Grid-stride: ogni thread elabora più celle se ntot > gridDim*blockDim
    i = (blockIdx().x - 1) * blockDim().x + tid
    @inbounds while i <= ntot
        ix = (i - 1) % nx + 1
        iy = (i - 1) ÷ nx + 1
        H  = Q[ix, iy, 1]
        qx = Q[ix, iy, 2]
        qy = Q[ix, iy, 3]
        η  = Q[ix, iy, 4]
        D      = H - η
        D_safe = ifelse(D > Float64(1e-6), D, Float64(1e-6))
        inv_D  = Float64(1.0) / D_safe
        c      = sqrt(p.gravit * D_safe)
        shmem[tid]              = max(shmem[tid],              abs(qx * inv_D) + c)
        shmem[tid + blockDim().x] = max(shmem[tid + blockDim().x], abs(qy * inv_D) + c)
        i += blockDim().x * gridDim().x
    end
    sync_threads()

    # Tree reduction intra-block (richiede blockDim potenza di 2)
    s = blockDim().x ÷ 2
    while s > 0
        if tid <= s
            shmem[tid]              = max(shmem[tid],              shmem[tid + s])
            shmem[tid + blockDim().x] = max(shmem[tid + blockDim().x], shmem[tid + s + blockDim().x])
        end
        sync_threads()
        s ÷= 2
    end

    # Thread 1 di ogni blocco → atomic inter-block
    if tid == 1
        atomic_max_f64!(λx_out, 1, shmem[1])
        atomic_max_f64!(λy_out, 1, shmem[blockDim().x + 1])
    end
    return nothing
end

"""
	Function which build the conical dune as initial condition for bottom elevation in the case of conical dune evolution test case
"""
function sediment_bump_IC!(η, D, xc, yc, nx, ny, depth, base)
	D .= depth .+ base

	# Set physical limits
	xll = 300; 
	xlr = 500;
	ylb = 400;
	ylt = 600;

	@inbounds for i ∈ 1:nx, j ∈ 1:ny
		η[i, j] = ( (xc[i] ≥ xll && xc[i] ≤ xlr) && (yc[j] ≥ ylb && yc[j] ≤ ylt) ) ? 
					base + sin(pi*(xc[i]-xll)/(0.5*ylb))^2 * sin(pi*(yc[j]-ylb)/(0.5*ylb))^2 : 0.1
	end
	
	return η, D
end

"""
	Function which build the sloped bed for the case of uniform flow test case
"""
function build_sloped_bed!(η, xslope, yslope, lx, ly, dx, dy, nx, ny)
	# I prefer positive values, so let's first evaluate the total elevation difference
	Δηtot = max(xslope*lx, yslope*ly)
	@inbounds for i ∈ 1:nx 
		η[i, :] .= Δηtot - dx*(i-1)*xslope
		ηx = η[i, 1]
		for j ∈ 1:ny
			η[i, j] = ηx - dy*(j-1)*yslope
		end
	end

	return nothing
end

"""
	Function for assigning initial condition based on the chosen test case
	argument: 
		- data		struct		julia version of the input file .txt
"""
@views function IC(data)
	# cfl, A_Grass, A_Meyer, A_Engelund, Manning, Ds, ρs, ρw, λp
	testcase = data.testcase
	QL = 0.0
	QR = 0.0
	ρw			= data.water_density		# Sediment density
	ρs			= data.sediment_density		# Sediment density
	Ds			= data.median_grain_size
	λp			= data.bed_porosity
	Δ 			= (ρs - ρw)/ρw


	if testcase == "dambreak"
		# physics
		lx		= data.lx
		ly  	= data.ly
		R       = data.radius	 			# Radius of the initial circular dam
		hins    = data.depth_max
		hout    = data.depth_min
		timeout = data.timeout				# 10.0

		# numerics
		nx		= data.nx
		ny		= data.ny
	
		# derived numerics
		dx, dy = lx / nx, ly / ny
		xc, yc = LinRange(dx / 2, lx - dx / 2, nx), LinRange(dy / 2, ly - dy / 2, ny)
	
		# DEFINE IC FOR h
		cx = 0.5lx
		cy = 0.5ly
		D = zeros(Float64, nx, ny) 				# water depth: D = H - η
		for i ∈ 1:nx
			for j ∈ 1:ny
				mask = sqrt((xc[i] - cx)^2 + (yc[j] - cy)^2)
				D[i, j] = mask <= R ? hins : hout				# Depth
			end
		end

		Q = zeros(Float64, 4, nx, ny)

		# fill the Q vector
		Q[4, :, :] .= data.bottom_level			#  η, [m]
		Q[1, :, :] .= Q[4, :, :] .+ D			#  H, [m]
	elseif testcase == "Xdambreak"
		# physics
		lx		= data.lx
		ly  	= data.ly
		hmax    = data.depth_max
		hmin    = data.depth_min
		timeout = data.timeout
		@show hmax hmin
		# numerics
		nx		= data.nx
		ny		= data.ny

		# derived numerics
		dx, dy = 2*lx / nx, 2*ly / ny
		xc, yc = LinRange(dx / 2, lx - dx / 2, nx), LinRange(dy / 2, ly - dy / 2, ny)

		Q = zeros(Float64, 4, nx, ny)
		for i ∈ 1:nx
			Q[1, i, :] .= 0.5*(hmax+hmin) + 0.5*(hmax - hmin)*tanh(-2/(sqrt(π)*1)*(xc[i]-500.0))
		end
		Q[4, :, :] .= data.bottom_level

	elseif testcase == "Xconicaldune"
		# physics
		lx 		= data.lx 
		ly 		= data.ly
		timeout = data.timeout
		qin 	= data.qin					# upstream discharge [m^2/s]
		D 		= data.depth_single_value
		base 	= data.bottom_level
		Manning = data.Manning

		# numerics
		nx = data.nx 
		ny = data.ny
		
		# derived numerics
		dx, dy = lx / nx, ly / ny
		xc, yc = LinRange(dx / 2, lx - dx / 2, nx), LinRange(dy / 2, ly - dy / 2, ny)

		H = zeros(Float64, nx, ny) 		# water depth: D = H - η
		η = zeros(Float64, nx, ny)
		Q = zeros(Float64, 4, nx, ny) 
	
		sediment_bump_IC!(η, H, xc, yc, nx, ny, D, base)		# Build bed and initial water depth

		Q[1, :, :]  = H
		Q[2, :, :] .= qin
		Q[3, :, :] .= 0.0 
		Q[4, :, :]  = η

		half = Int64(floor(ny/2))
		QL = @SVector [Q[1, 1,   half], Q[2, 1,   half], Q[3, 1,   half], Q[4, 1,   half]]
		QR = @SVector [Q[1, end, half], Q[2, end, half], Q[3, end, half], Q[4, end, half]]

		# Compute the initial Froude to have an idea of the intensity of the solid 
		# transport, also θ
		depth = QL[1] - QL[4]
		Fr = qin / (depth * sqrt(9.81 * depth))
		Sfabs_qabs = friction(depth, qin, Manning)
		Sfx = Sfabs_qabs * qin
		θ  = depth * sqrt(Sfx^2) / (Δ * Ds)
		ds = Ds/depth
		β  = ly / (2*depth)
		
		@printf("Initial θ = %.3f \nInitial ds = %.3f \nInitial β = %.3f \nInitial Fr = %.3f \nqin = %.2f \n", θ, ds, β, Fr, qin)

	
	elseif testcase == "lakeatrest"
		# physics
		lx 		= data.lx 
		ly 		= data.ly
		timeout = data.timeout
		H 		= data.depth_single_value		# [m], water elevetion
		step1 	= data.step1					# [m], bottom step 1
		step2 	= data.step2					# [m], bottom step 2
		step3 	= data.step3					# [m], bottom step 3
		step4 	= data.step4					# [m], bottom step 4

		# numerics
		nx 		= data.nx
		ny 		= data.ny

		# derived numerics
		dx, dy = lx / nx, ly / ny
		xc, yc = LinRange(dx / 2, lx - dx / 2, nx), LinRange(dy / 2, ly - dy / 2, ny)

		Q = zeros(Float64, 4, nx, ny)

		# fill the Q vector
		Q[1, :, :] .= H 						#  h, [m]

		halfID = Int64(floor(0.5*nx))
		Q[4, 1:halfID  , 1:halfID  ] .= step1	#  η, [m]
		Q[4, halfID:end, 1:halfID  ] .= step2	#  η, [m]
		Q[4, 1:halfID  , halfID:end] .= step3	#  η, [m]
		Q[4, halfID:end, halfID:end] .= step4	#  η, [m]

	elseif testcase == "Xuniformflow"
		# physics
		lx 		= data.lx 
		ly 		= data.ly
		timeout = data.timeout
		xslope	= data.x_slope
		yslope	= data.y_slope
		depth 	= data.depth_single_value 
		Manning = data.Manning

		# numerics
		nx 		= data.nx
		ny 		= data.ny

		# derived numerics
		dx, dy = lx / nx, ly / ny
		xc, yc = LinRange(dx / 2, lx - dx / 2, nx), LinRange(dy / 2, ly - dy / 2, ny)

		# build the sloped bed
		η = zeros(Float64, nx, ny)
		build_sloped_bed!(η, xslope, yslope, lx, ly, dx, dy, nx, ny)

		# let's now evaluate the uniform discharge related to that water depth
		qin = Q_formula(ly, depth, 1/Manning, xslope)/ly	# [m^2/s]
		
		Q = zeros(Float64, 4, nx, ny)
		
		Q[1, :, :]  = η .+ depth
		Q[2, :, :] .= qin
		Q[3, :, :] .= 0.0
		Q[4, :, :]  = η

		half = Int64(floor(ny/2))
		QL = @SVector [Q[1, 1,   half], Q[2, 1,   half], Q[3, 1,   half], Q[4, 1,   half]]
		QR = @SVector [Q[1, end, half], Q[2, end, half], Q[3, end, half], Q[4, end, half]]

		# Compute the initial Froude to have an idea of the intensity of the solid 
		# transport, also θ
		Fr = qin / (depth * sqrt(9.81 * depth))
		Sfabs_qabs = friction(depth, qin, Manning)
		Sfx = Sfabs_qabs * qin
		θ  = depth * sqrt(Sfx^2) / (Δ * Ds)
		@printf("Initial Froude number = %.3f \nInitial Shields parameter = %.3f \n", Fr, θ)


		error("Testcase not recognized. Please choose a valid testcase.")
	end

	
	sqrtgΔDscubeoverPorosity = sqrt(9.81 * Δ * Ds^3)/(1-λp)
	_ΔDs = 1.0/(Δ*Ds)

	# Fill the fields of myparameters
	p = Params.myparameters(	
		9.81,						# gravity
		data.cfl, 					# CFL
		data.A_Grass,				# A Grass (A*q^m)
		3, 							# m Grass
		data.A_MeyerPeterMuller,	# A Meyer-Peter & Muller
		1.5,						# m Meyer-Peter & Muller 
		0.047, 						# Critical Shields parameter
		data.A_EngelundHansen,		# A Engelund-Hansen
		2.5, 						# m Engelund-Hansen
		Ds, 						# Median Grain Size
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


	return Q, QL, QR, timeout, p 
end

"""
	Function for assigning initial condition based on the chosen test case. This method allow to chose the mesh size outside the data struct
			argument: 
		- data		struct		julia version of the input file .txt
		- nx		Int			customable mesh resolution along x
		- ny		Int			customable mesh resolution along y
"""
@views function IC(data, nx, ny)
	# cfl, A_Grass, A_Meyer, A_Engelund, Manning, Ds, ρs, ρw, λp
	testcase = data.testcase
	QL = 0.0
	QR = 0.0
	ρw			= data.water_density		# Sediment density
	ρs			= data.sediment_density		# Sediment density
	Ds			= data.median_grain_size
	λp			= data.bed_porosity
	Δ 			= (ρs - ρw)/ρw


	if testcase == "dambreak"
		# physics
		lx		= data.lx
		ly  	= data.ly
		R       = data.radius	 			# Radius of the initial circular dam
		hins    = data.depth_max
		hout    = data.depth_min
		timeout = data.timeout				# 10.0

		# # numerics
		# nx		= data.nx
		# ny		= data.ny
	
		# derived numerics
		dx, dy = lx / nx, ly / ny
		xc, yc = LinRange(dx / 2, lx - dx / 2, nx), LinRange(dy / 2, ly - dy / 2, ny)
	
		# DEFINE IC FOR h
		cx = 0.5lx
		cy = 0.5ly
		D = zeros(Float64, nx, ny) 				# water depth: D = H - η
		for i ∈ 1:nx
			for j ∈ 1:ny
				mask = sqrt((xc[i] - cx)^2 + (yc[j] - cy)^2)
				D[i, j] = mask <= R ? hins : hout				# Depth
			end
		end

		Q = zeros(Float64, 4, nx, ny)

		# fill the Q vector
		Q[4, :, :] .= data.bottom_level			#  η, [m]
		Q[1, :, :] .= Q[4, :, :] .+ D			#  H, [m]
	elseif testcase == "Xdambreak"
		# physics
		lx		= data.lx
		ly  	= data.ly
		hmax    = data.depth_max
		hmin    = data.depth_min
		timeout = data.timeout

		# # numerics
		# nx		= data.nx
		# ny		= data.ny

		# derived numerics
		dx, dy = 2*lx / nx, 2*ly / ny
		xc, yc = LinRange(dx / 2, lx - dx / 2, nx), LinRange(dy / 2, ly - dy / 2, ny)

		Q = zeros(Float64, 4, nx, ny)
		for i ∈ 1:nx
			Q[1, i, :] .= 0.5*(hmax+hmin) + 0.5*(hmax - hmin)*tanh(-2/(sqrt(π)*10)*(xc[i]-5000.0))
		end
		Q[4, :, :] .= data.bottom_level

	elseif testcase == "Ydambreak"
		# physics
		lx		= data.lx
		ly  	= data.ly
		hmax    = data.depth_max
		hmin    = data.depth_min
		timeout = data.timeout

		# # numerics
		# nx		= data.nx
		# ny		= data.ny

		# derived numerics
		dx, dy = 2*lx / nx, 2*ly / ny
		xc, yc = LinRange(dx / 2, lx - dx / 2, nx), LinRange(dy / 2, ly - dy / 2, ny)

		Q = zeros(Float64, 4, nx, ny)
		for j ∈ 1:ny
			Q[1, :, j] .= 0.5*(hmax+hmin) + 0.5*(hmax - hmin)*tanh(-2/(sqrt(π)*10)*(yc[j]-5000.0))
		end
		Q[4, :, :] .= data.bottom_level

	elseif testcase == "Xconicaldune"
		# physics
		lx 		= data.lx 
		ly 		= data.ly
		timeout = data.timeout
		qin 	= data.qin					# upstream discharge [m^2/s]
		D 		= data.depth_single_value
		base 	= data.bottom_level
		Manning = data.Manning

		# # numerics
		# nx = data.nx 
		# ny = data.ny
		
		# derived numerics
		dx, dy = lx / nx, ly / ny
		xc, yc = LinRange(dx / 2, lx - dx / 2, nx), LinRange(dy / 2, ly - dy / 2, ny)

		H = zeros(Float64, nx, ny) 		# water depth: D = H - η
		η = zeros(Float64, nx, ny)
		Q = zeros(Float64, 4, nx, ny) 
	
		sediment_bump_IC!(η, H, xc, yc, nx, ny, D, base)		# Build bed and initial water depth

		Q[1, :, :]  = H
		Q[2, :, :] .= qin
		Q[3, :, :] .= 0.0 
		Q[4, :, :]  = η

		half = Int64(floor(ny/2))
		QL = @SVector [Q[1, 1,   half], Q[2, 1,   half], Q[3, 1,   half], Q[4, 1,   half]]
		QR = @SVector [Q[1, end, half], Q[2, end, half], Q[3, end, half], Q[4, end, half]]

		# Compute the initial Froude to have an idea of the intensity of the solid 
		# transport, also θ
		depth = QL[1] - QL[4]
		Fr = qin / (depth * sqrt(9.81 * depth))
		Sfabs_qabs = friction(depth, qin, Manning)
		Sfx = Sfabs_qabs * qin
		θ  = depth * sqrt(Sfx^2) / (Δ * Ds)
		ds = Ds/depth
		β  = ly / (2*depth)
		
		@printf("Initial θ = %.3f \nInitial ds = %.3f \nInitial β = %.3f \nInitial Fr = %.3f \nqin = %.2f \n", θ, ds, β, Fr, qin)

	elseif testcase == "Yconicaldune"
		# physics
		lx 		= data.lx 
		ly 		= data.ly
		timeout = data.timeout
		qin 	= data.qin					# upstream discharge [m^2/s]
		D 		= data.depth_single_value
		base 	= data.bottom_level
		Manning = data.Manning

		# # numerics
		# nx = data.nx 
		# ny = data.ny
		
		# derived numerics
		dx, dy = lx / nx, ly / ny
		xc, yc = LinRange(dx / 2, lx - dx / 2, nx), LinRange(dy / 2, ly - dy / 2, ny)

		H = zeros(Float64, nx, ny) 		# water depth: D = H - η
		η = zeros(Float64, nx, ny)
		Q = zeros(Float64, 4, nx, ny) 
	
		sediment_bump_IC!(η, H, xc, yc, nx, ny, D, base)		# Build bed and initial water depth
		nx != ny && error("η definition is wrong, a simple trasposition is not sufficient.")
		Q[1, :, :]  = H
		Q[2, :, :] .= 0.0
		Q[3, :, :] .= qin 
		Q[4, :, :]  = η' 

		half = Int64(floor(ny/2))
		QL = @SVector [Q[1, half,   1], Q[2, half,   1], Q[3, half,   1], Q[4, half,   1]]
		QR = @SVector [Q[1, half, end], Q[2, half, end], Q[3, half, end], Q[4, half, end]]
		
		depth = QL[1] - QL[4]
		Fr = qin / (depth * sqrt(9.81 * depth))
		Sfabs_qabs = friction(depth, qin, Manning)
		Sfy = Sfabs_qabs * qin
		θ  = depth * sqrt(Sfy^2) / (Δ * Ds)
		ds = Ds/depth
		β  = lx / (2*depth)
		
		@printf("Initial θ = %.3f \nInitial ds = %.3f \nInitial β = %.3f \nInitial Fr = %.3f \nqin = %.2f \n", θ, ds, β, Fr, qin)

	elseif testcase == "lakeatrest"
		# physics
		lx 		= data.lx 
		ly 		= data.ly
		timeout = data.timeout
		H 		= data.depth_single_value		# [m], water elevetion
		step1 	= data.step1					# [m], bottom step 1
		step2 	= data.step2					# [m], bottom step 2
		step3 	= data.step3					# [m], bottom step 3
		step4 	= data.step4					# [m], bottom step 4

		# # numerics
		# nx 		= data.nx
		# ny 		= data.ny

		# derived numerics
		dx, dy = lx / nx, ly / ny
		xc, yc = LinRange(dx / 2, lx - dx / 2, nx), LinRange(dy / 2, ly - dy / 2, ny)

		Q = zeros(Float64, 4, nx, ny)

		# fill the Q vector
		Q[1, :, :] .= H 						#  h, [m]

		halfID = Int64(floor(0.5*nx))
		Q[4, 1:halfID  , 1:halfID  ] .= step1	#  η, [m]
		Q[4, halfID:end, 1:halfID  ] .= step2	#  η, [m]
		Q[4, 1:halfID  , halfID:end] .= step3	#  η, [m]
		Q[4, halfID:end, halfID:end] .= step4	#  η, [m]

	elseif testcase == "Xuniformflow"
		# physics
		lx 		= data.lx 
		ly 		= data.ly
		timeout = data.timeout
		xslope	= data.x_slope
		yslope	= data.y_slope
		depth 	= data.depth_single_value 
		Manning = data.Manning

		# # numerics
		# nx 		= data.nx
		# ny 		= data.ny

		# derived numerics
		dx, dy = lx / nx, ly / ny
		xc, yc = LinRange(dx / 2, lx - dx / 2, nx), LinRange(dy / 2, ly - dy / 2, ny)

		# build the sloped bed
		η = zeros(Float64, nx, ny)
		build_sloped_bed!(η, xslope, yslope, lx, ly, dx, dy, nx, ny)

		# let's now evaluate the uniform discharge related to that water depth
		qin = Q_formula(ly, depth, 1/Manning, xslope)/ly	# [m^2/s]
		
		Q = zeros(Float64, 4, nx, ny)
		
		Q[1, :, :]  = η .+ depth
		Q[2, :, :] .= qin
		Q[3, :, :] .= 0.0
		Q[4, :, :]  = η

		half = Int64(floor(ny/2))
		QL = @SVector [Q[1, 1,   half], Q[2, 1,   half], Q[3, 1,   half], Q[4, 1,   half]]
		QR = @SVector [Q[1, end, half], Q[2, end, half], Q[3, end, half], Q[4, end, half]]

		# Compute the initial Froude to have an idea of the intensity of the solid 
		# transport, also θ
		Fr = qin / (depth * sqrt(9.81 * depth))
		Sfabs_qabs = friction(depth, qin, Manning)
		Sfx = Sfabs_qabs * qin
		θ  = depth * sqrt(Sfx^2) / (Δ * Ds)
		@printf("Initial Froude number = %.3f \nInitial Shields parameter = %.3f \n", Fr, θ)

	elseif testcase == "Yuniformflow"
		# physics
		lx 		= data.lx 
		ly 		= data.ly
		timeout = data.timeout
		xslope	= data.x_slope
		yslope	= data.y_slope
		depth 	= data.depth_single_value 
		Manning = data.Manning

		# # numerics
		# nx 		= data.nx
		# ny 		= data.ny
		
		# derived numerics
		dx, dy = lx / nx, ly / ny
		xc, yc = LinRange(dx / 2, lx - dx / 2, nx), LinRange(dy / 2, ly - dy / 2, ny)

		# build the sloped bed
		η = zeros(Float64, nx, ny)
		build_sloped_bed!(η, xslope, yslope, lx, ly, dx, dy, nx, ny)

		# let's now evaluate the uniform discharge related to that water depth
		qin = Q_formula(lx, depth, 1/Manning, yslope)/lx	# [m^2/s]
		
		Q = zeros(Float64, 4, nx, ny)
		
		Q[1, :, :]  = η .+ depth
		Q[2, :, :] .= 0.0
		Q[3, :, :] .= qin
		Q[4, :, :]  = η

		half = Int64(floor(nx/2))
		QL = @SVector [Q[1, half,   1], Q[2, half,   1], Q[3, half,   1], Q[4, half,   1]]
		QR = @SVector [Q[1, half, end], Q[2, half, end], Q[3, half, end], Q[4, half, end]]

		Fr = qin / (depth * sqrt(9.81 * depth))
		Sfabs_qabs = friction(depth, qin, Manning)
		Sfy = Sfabs_qabs * qin
		θ  = depth * sqrt(Sfy^2) / (Δ * Ds)
		@printf("Initial Froude number = %.3f \nInitial Shields parameter = %.3f \n", Fr, θ)

	elseif testcase == "barsevolution"
		#=
		Bisogna mettersi nella condizione in cui i parametri β ds θ
		es: θ = 0.18 (Shields)
		    β = 14 = B0/2D0
			ds = 0.03 = Ds/D0
		=#

		# physics
		lx 		= data.lx 
		ly 		= data.ly
		timeout = data.timeout
		xslope	= data.x_slope
		yslope	= data.y_slope
		depth 	= data.depth_single_value 
		Ds 		= data.median_grain_size
		Manning = data.Manning

		# # numerics
		# nx 		= data.nx
		# ny 		= data.ny

		# derived numerics
		dx, dy = lx / nx, ly / ny
		xc, yc = LinRange(dx / 2, lx - dx / 2, nx), LinRange(dy / 2, ly - dy / 2, ny)

		# build the sloped bed
		η = zeros(Float64, nx, ny)
		build_sloped_bed!(η, xslope, yslope, lx, ly, dx, dy, nx, ny)

		# let's now evaluate the uniform discharge related to that water depth
		qin = Q_formula(ly, depth, 1/Manning, xslope)/ly	# [m^2/s]
		
		Q = zeros(Float64, 4, nx, ny)
		
		Q[1, :, :]  = η .+ depth
		Q[2, :, :] .= qin
		Q[3, :, :] .= 0.0
		Q[4, :, :]  = η

		half = Int64(floor(ny/2))
		QL = @SVector [Q[1, 1,   half], Q[2, 1,   half], Q[3, 1,   half], Q[4, 1,   half]]
		QR = @SVector [Q[1, end, half], Q[2, end, half], Q[3, end, half], Q[4, end, half]]

		# Compute the initial Froude to have an idea of the intensity of the solid 
		# transport, also θ
		Fr = qin / (depth * sqrt(9.81 * depth))
		Sfabs_qabs = friction(depth, qin, Manning)
		Sfx = Sfabs_qabs * qin
		θ  = depth * sqrt(Sfx^2) / (Δ * Ds)
		ds = Ds/depth
		β  = ly / (2*depth)
		
		@printf("Initial θ = %.3f \nInitial ds = %.3f \nInitial β = %.3f \nInitial Fr = %.3f \nqin = %.2f \n", θ, ds, β, Fr, qin)
	else 
		error("Testcase not recognized. Please choose a valid testcase.")
	end

	
	sqrtgΔDscubeoverPorosity = sqrt(9.81 * Δ * Ds^3)/(1-λp)
	_ΔDs = 1.0/(Δ*Ds)

	# Fill the fields of myparameters
	p = Params.myparameters(	
		9.81,						# gravity
		data.cfl, 					# CFL
		data.A_Grass,				# A Grass (A*q^m)
		3, 							# m Grass
		data.A_MeyerPeterMuller,	# A Meyer-Peter & Muller
		1.5,						# m Meyer-Peter & Muller 
		0.047, 						# Critical Shields parameter
		data.A_EngelundHansen,		# A Engelund-Hansen
		2.5, 						# m Engelund-Hansen
		Ds, 						# Median Grain Size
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


	return Q, QL, QR, timeout, p 
end

"""
	This kernel compute the local slope for each grid point using central finite differences at point (i,j) between (i-1,j) and (i+1,j) 
	for x local slope, and between (i, j-1) and (i, j+1). At the borders only the orthogonally closest internal point is considerd.
	arguments:
		- local_slopes		size(nx, ny, 2)		->		CuArray, updated into the kernel, local slopes
		- Q					size(nx, ny, 4)		-> 		CuArray, input, state variables
		- _dx, _dy, _2dx, _2dy					-> 		scalars, input, 1/dx, 1/dy, 1/(2*dx), 1/(2*dy)
"""
function compute_local_slopes!(local_slopes, Q, _dx, _dy, _2dx, _2dy, p)
	nx = p.xpoints
	ny = p.ypoints

	# indices for the kernel function loop
	i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y

	if (i ≥ 1 && i ≤ nx) && (j ≥ 1 && j ≤ ny)
	    η_ij     = Q[i, j, 4]
        η_ip1j   = (i < nx)  ? Q[i+1, j, 4] : η_ij
        η_im1j   = (i > 1)   ? Q[i-1, j, 4] : η_ij
        η_ijp1   = (j < ny)  ? Q[i, j+1, 4] : η_ij
        η_ijm1   = (j > 1)   ? Q[i, j-1, 4] : η_ij

		if (i == 1)
			local_slopes[i, j, 1] = (η_ip1j - η_ij) * _dx			# ∂η/∂x
		elseif (i == nx)
			local_slopes[i, j, 1] = (η_ij - η_im1j) * _dx			# ∂η/∂x
		else
			local_slopes[i, j, 1] = (η_ip1j - η_im1j) * _2dx		# ∂η/∂x
		end
		if (j == 1)
			local_slopes[i, j, 2] = (η_ijp1 - η_ij) * _dy			# ∂η/∂y
		elseif (j == ny)
			local_slopes[i, j, 2] = (η_ij - η_ijm1) * _dy			# ∂η/∂y
		else
			local_slopes[i, j, 2] = (η_ijp1 - η_ijm1) * _2dy		# ∂η/∂y
		end
	end	
	return nothing
end

"""
	Function provifing the common part of friction, as follows from the definition
"""
@inline friction(D, qabs, nf)::Float64 = qabs*nf*nf/(D*D*D*cbrt(D))

"""
	Function computing the hydraulic radius [m] from its definition, based on water depth and channel width
"""
@inline Hyd_radius(B, d) = (B*d)/(2*d + B)

"""
	Function computing the uniform flow discharge [m^3/s] based on channel width, water depth, Gauckler-Strickler coefficient and bottom slope
"""
@inline Q_formula(B, d, Ks, iF) = B * d * Ks * Hyd_radius(B,d)^(2/3) * iF^(1/2)

"""
	Kernel solving the ODE related to source terms and updating the state variable Q.
	arguments:
		- Q			size(nx, ny, 4)		-> 		CuArray, State variable, updated within the kernel
		- dt		Int					-> 		Int, time step size
		- p			struct				-> 		struct, parameters
"""
function source_step!(Q, dt, p)
	nx = p.xpoints
	ny = p.ypoints

	i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
	j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
	
	@inbounds if (i ≥ 2 && i ≤ nx-1) && (j ≥ 2 && j ≤ ny-1)
		# Qij = @SVector [Q[i, j, 1], Q[i, j, 2], Q[i, j, 3], Q[i, j, 4]] # Q[i, j, :]
		H 	= Q[i, j, 1] 
		qx 	= Q[i, j, 2]
		qy 	= Q[i, j, 3]
		η 	= Q[i, j, 4]
		D 	= H - η
		qabs2 = qx*qx + qy*qy

		if qabs2 ≥ 1.e-12
			RKS2, RKS3 = RKS(D, qx, qy, qabs2, dt, p.Manning, p.gravit)
			# RKS2 = 1.0
			# RKS3 = 1.0
			# Q[1, i, j] = H  + dt * 0.0
			Q[i, j, 2] = qx + dt * RKS2
			Q[i, j, 3] = qy + dt * RKS3
			# Q[4, i, j] = η  + dt * 0.0
		end
	end
	return nothing
end
