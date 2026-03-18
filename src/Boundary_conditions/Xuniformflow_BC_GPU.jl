function Boundary_conditions!(Q, QL, QR, p)
	nx = p.xpoints
	ny = p.ypoints

	# i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    # j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
	
	idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
	idxmax = 2*(nx+ny) - 8
	@inbounds if idx ≤ idxmax
        # mappatura idx → (i,j) sul perimetro
        if idx ≤ nx-2          # bordo inferiore j=1 (escl. angoli)
            i = idx+1; j = 1							# [2,1] -> [nx-1,1]
			# Bottom wall (y = 0)
			Q[i, j, 1] =  Q[i, j+1, 1] # H
			Q[i, j, 2] =  Q[i, j+1, 2] # qx
			Q[i, j, 3] = -Q[i, j+1, 3] # qy
			Q[i, j, 4] =  Q[i, j+1, 4] # η
        elseif idx ≤ 2*nx - 4    # bordo superiore j=ny (escl. angoli)
            i = idx - nx + 3; j = ny						# [2,ny] -> [nx-1,ny]
			# Top wall (y = ly)
			Q[i, j, 1] =  Q[i, j-1, 1] # H
			Q[i, j, 2] =  Q[i, j-1, 2] # qx
			Q[i, j, 3] = -Q[i, j-1, 3] # qy
			Q[i, j, 4] =  Q[i, j-1, 4] # η
        elseif idx ≤ 2*nx + ny - 6   # bordo sinistro i=1 (escl. angoli)
            i = 1; j = idx - 2*nx + 5					# [1, 2] -> [1, ny - 1]
			# Left fixed discharge (x = 0)
			Q[i, j, 1] =  QL[1] # H
			Q[i, j, 2] =  QL[2] # qx
			Q[i, j, 3] =  QL[3] # qy
			Q[i, j, 4] =  QL[4] # η
        else                  # bordo destro i=nx (escl. angoli)
            i = nx; j = idx - 2*nx - ny + 7			# [nx, 2] -> [nx, ny-2]
			# Right free outflow (x = lx)
			Q[i, j, 1] = QR[1] # H
			Q[i, j, 2] = QR[2] # qx
			Q[i, j, 3] = QR[3] # qy
			Q[i, j, 4] = QR[4] # η
		end		
    end

	@inbounds begin
		# left-bottom corner
		Q[1, 1, 1]  =  Q[1, 2, 1] # dx
		Q[1, 1, 2]  = -Q[1, 2, 2]
		Q[1, 1, 3]  =  Q[1, 2, 3]
		Q[1, 1, 4]  =  Q[1, 2, 4]
		# left-top corner
		Q[1, ny, 1] =  Q[1, ny-1, 1] # dx
		Q[1, ny, 2] = -Q[1, ny-1, 2]
		Q[1, ny, 3] =  Q[1, ny-1, 3]
		Q[1, ny, 4] =  Q[1, ny-1, 4]
		# right-bottom corner
		Q[nx, 1, 1]  = 	Q[nx-1, 1, 1] # sx
		Q[nx, 1, 2]  = -Q[nx-1, 1, 2]
		Q[nx, 1, 3]  =  Q[nx-1, 1, 3]
		Q[nx, 1, 4]  =  Q[nx-1, 1, 4]
		# right-top corner
		Q[nx, ny, 1] =  Q[nx-1, ny, 1] # sx
		Q[nx, ny, 2] = -Q[nx-1, ny, 2]
		Q[nx, ny, 3] =  Q[nx-1, ny, 3]
		Q[nx, ny, 4] =  Q[nx-1, ny, 4]
	end

	return nothing
end # BC for the Xuniformflow
