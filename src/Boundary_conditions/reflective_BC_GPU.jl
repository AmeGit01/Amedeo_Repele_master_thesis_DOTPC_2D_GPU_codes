#=
The BC contained here are valide for the cases:
	- dambreak
	- Xdambreak
	- Ydambreak
	- lakeatrest
=#
function Boundary_conditions!(Q, QL, QR, p)
	nx = p.xpoints
    ny = p.ypoints
	
	# QL and QR here are only needed for consistency with the other functions

	# i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
	# j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
	idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
	idxmax = 2*(nx+ny) - 8
	@inbounds if idx ≤ idxmax
        # mappatura idx → (i,j) sul perimetro
        if idx ≤ nx-2          # bordo inferiore j=1 (escl. angoli)
            i = idx+1; j = 1							# [2,1] -> [nx-1,1]
			Q[i, j, 1] =  Q[i, j+1, 1] # H
			Q[i, j, 2] =  Q[i, j+1, 2] # qx
			Q[i, j, 3] = -Q[i, j+1, 3] # qy
			Q[i, j, 4] =  Q[i, j+1, 4] # η
        elseif idx ≤ 2*nx - 4    # bordo superiore j=ny (escl. angoli)
            i = idx - nx + 3; j = ny						# [2,ny] -> [nx-1,ny]
			Q[i, j, 1] =  Q[i, j-1, 1] # H
			Q[i, j, 2] =  Q[i, j-1, 2] # qx
			Q[i, j, 3] = -Q[i, j-1, 3] # qy
			Q[i, j, 4] =  Q[i, j-1, 4] # η
        elseif idx ≤ 2*nx + ny - 6   # bordo sinistro i=1 (escl. angoli)
            i = 1; j = idx - 2*nx + 5					# [1, 2] -> [1, ny - 1]
			Q[i, j, 1]  =  Q[i+1, j, 1] # H
			Q[i, j, 2]  = -Q[i+1, j, 2] # qx
			Q[i, j, 3]  =  Q[i+1, j, 3] # qy
			Q[i, j, 4]  =  Q[i+1, j, 4] # η	
        else                  # bordo destro i=nx (escl. angoli)
            i = nx; j = idx - 2*nx - ny + 7			# [nx, 2] -> [nx, ny-2]
        	Q[i, j, 1] =  Q[i-1, j, 1] # H
			Q[i, j, 2] = -Q[i-1, j, 2] # qx
			Q[i, j, 3] =  Q[i-1, j, 3] # qy
			Q[i, j, 4] =  Q[i-1, j, 4] # η
		end		
		# @cuprintln("idx = $idx => (i, j) = ($i, $j)")
    end

	@inbounds begin
		# left-bottom corner
		Q[1, 1, 1]  =  Q[2, 2, 1] # dx
		Q[1, 1, 2]  = -Q[2, 2, 2]
		Q[1, 1, 3]  = -Q[2, 2, 3]
		Q[1, 1, 4]  =  Q[2, 2, 4]
		# left-top corner
		Q[1, ny, 1] =  Q[2, ny-1, 1] # dx
		Q[1, ny, 2] = -Q[2, ny-1, 2]
		Q[1, ny, 3] = -Q[2, ny-1, 3]
		Q[1, ny, 4] =  Q[2, ny-1, 4]
		# right-bottom corner
		Q[nx, 1, 1]  = 	Q[nx-1, 2, 1] # sx
		Q[nx, 1, 2]  = -Q[nx-1, 2, 2]
		Q[nx, 1, 3]  = -Q[nx-1, 2, 3]
		Q[nx, 1, 4]  =  Q[nx-1, 2, 4]
		# right-top corner
		Q[nx, ny, 1] =  Q[nx-1, ny-1, 1] # sx
		Q[nx, ny, 2] = -Q[nx-1, ny-1, 2]
		Q[nx, ny, 3] = -Q[nx-1, ny-1, 3]
		Q[nx, ny, 4] =  Q[nx-1, ny-1, 4]
	end
	return nothing
end # BC for the dambreak test case

@inline function _apply_BC!(Q, i, j, nx, ny)
	@inbounds begin
		if (j > 1 && j < ny)
			if (i==1)		# left boundary
				Q[i, j, 1]  =  Q[i+1, j, 1] # H
				Q[i, j, 2]  = -Q[i+1, j, 2] # qx
				Q[i, j, 3]  =  Q[i+1, j, 3] # qy
				Q[i, j, 4]  =  Q[i+1, j, 4] # η		
			elseif (i==nx)	# right boundary
				Q[i, j, 1] =  Q[i-1, j, 1] # H
				Q[i, j, 2] = -Q[i-1, j, 2] # qx
				Q[i, j, 3] =  Q[i-1, j, 3] # qy
				Q[i, j, 4] =  Q[i-1, j, 4] # η
			end
		end		
		
		if (i > 1 && i < nx)
			if (j==1)		# bottom boundary	j==1 c'è il problema
				Q[i, j, 1] =  Q[i, j+1, 1] # H
				Q[i, j, 2] =  Q[i, j+1, 2] # qx
				Q[i, j, 3] = -Q[i, j+1, 3] # qy
				Q[i, j, 4] =  Q[i, j+1, 4] # η
			elseif (j==ny)	# top boundary
				Q[i, j, 1] =  Q[i, j-1, 1] # H
				Q[i, j, 2] =  Q[i, j-1, 2] # qx
				Q[i, j, 3] = -Q[i, j-1, 3] # qy
				Q[i, j, 4] =  Q[i, j-1, 4] # η
			end
		end

		# left-bottom corner
		Q[1, 1, 1]  =  Q[2, 2, 1] # dx
		Q[1, 1, 2]  = -Q[2, 2, 2]
		Q[1, 1, 3]  = -Q[2, 2, 3]
		Q[1, 1, 4]  =  Q[2, 2, 4]
		# left-top corner
		Q[1, ny, 1] =  Q[2, ny-1, 1] # dx
		Q[1, ny, 2] = -Q[2, ny-1, 2]
		Q[1, ny, 3] = -Q[2, ny-1, 3]
		Q[1, ny, 4] =  Q[2, ny-1, 4]
		# right-bottom corner
		Q[nx, 1, 1]  = 	Q[nx-1, 2, 1] # sx
		Q[nx, 1, 2]  = -Q[nx-1, 2, 2]
		Q[nx, 1, 3]  = -Q[nx-1, 2, 3]
		Q[nx, 1, 4]  =  Q[nx-1, 2, 4]
		# right-top corner
		Q[nx, ny, 1] =  Q[nx-1, ny-1, 1] # sx
		Q[nx, ny, 2] = -Q[nx-1, ny-1, 2]
		Q[nx, ny, 3] = -Q[nx-1, ny-1, 3]
		Q[nx, ny, 4] =  Q[nx-1, ny-1, 4]
	end
	return nothing
end

function BC_x!(Q, QL, QR, p)
	nx = p.xpoints
    ny = p.ypoints
	
	i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
	j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
	
	@inbounds if (i ≤ nx && j ≤ ny)
		if (i == 1) #  && 1 ≤ j ≤ ny
			# Left wall (x = 0)
			Q[1, i, j] =  Q[1, i+1, j] # H
			Q[2, i, j] = -Q[2, i+1, j] # qx
			Q[3, i, j] =  Q[3, i+1, j] # qy
			Q[4, i, j] =  Q[4, i+1, j] # η
		elseif (i == nx) # && 1 ≤ j ≤ ny
			# Right wall (x = lx)
			Q[1, i, j] =  Q[1, i-1, j] # H
			Q[2, i, j] = -Q[2, i-1, j] # qx
			Q[3, i, j] =  Q[3, i-1, j] # qy
			Q[4, i, j] =  Q[4, i-1, j] # η
		end
	end
	
	return nothing
end

function BC_y!(Q, QL, QR, p)
	nx = p.xpoints
    ny = p.ypoints
	
	i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
	j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
	
	@inbounds if (i ≤ nx && j ≤ ny)
		if (j == 1) # && 1 ≤ i ≤ ny
			# Bottom wall (y = 0)
			Q[1, i, j] =  Q[1, i, j+1] # H
			Q[2, i, j] =  Q[2, i, j+1] # qx
			Q[3, i, j] = -Q[3, i, j+1] # qy
			Q[4, i, j] =  Q[4, i, j+1] # η
		elseif (j == ny) # && 1 ≤ i ≤ ny
			# Top wall (y = ly)
			Q[1, i, j] =  Q[1, i, j-1] # H
			Q[2, i, j] =  Q[2, i, j-1] # qx
			Q[3, i, j] = -Q[3, i, j-1] # qy
			Q[4, i, j] =  Q[4, i, j-1] # η
		end
	end
	
	return nothing
end

#= ORIGINAL FUNCTIONING
function Boundary_conditions!(Q, QL, QR, p)
	nx = p.xpoints
    ny = p.ypoints
	
	# QL and QR here are only needed for consistency with the other functions

	i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
	j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
	
	@inbounds begin
		if (j > 1 && j < ny)
			if (i==1)		# left boundary
				Q[i, j, 1]  =  Q[i+1, j, 1] # H
				Q[i, j, 2]  = -Q[i+1, j, 2] # qx
				Q[i, j, 3]  =  Q[i+1, j, 3] # qy
				Q[i, j, 4]  =  Q[i+1, j, 4] # η		
			elseif (i==nx)	# right boundary
				Q[i, j, 1] =  Q[i-1, j, 1] # H
				Q[i, j, 2] = -Q[i-1, j, 2] # qx
				Q[i, j, 3] =  Q[i-1, j, 3] # qy
				Q[i, j, 4] =  Q[i-1, j, 4] # η
			end
		end		
		
		if (i > 1 && i < nx)
			if (j==1)		# bottom boundary	j==1 c'è il problema
				Q[i, j, 1] =  Q[i, j+1, 1] # H
				Q[i, j, 2] =  Q[i, j+1, 2] # qx
				Q[i, j, 3] = -Q[i, j+1, 3] # qy
				Q[i, j, 4] =  Q[i, j+1, 4] # η
			elseif (j==ny)	# top boundary
				Q[i, j, 1] =  Q[i, j-1, 1] # H
				Q[i, j, 2] =  Q[i, j-1, 2] # qx
				Q[i, j, 3] = -Q[i, j-1, 3] # qy
				Q[i, j, 4] =  Q[i, j-1, 4] # η
			end
		end

		# left-bottom corner
		Q[1, 1, 1]  =  Q[2, 2, 1] # dx
		Q[1, 1, 2]  = -Q[2, 2, 2]
		Q[1, 1, 3]  = -Q[2, 2, 3]
		Q[1, 1, 4]  =  Q[2, 2, 4]
		# left-top corner
		Q[1, ny, 1] =  Q[2, ny-1, 1] # dx
		Q[1, ny, 2] = -Q[2, ny-1, 2]
		Q[1, ny, 3] = -Q[2, ny-1, 3]
		Q[1, ny, 4] =  Q[2, ny-1, 4]
		# right-bottom corner
		Q[nx, 1, 1]  = 	Q[nx-1, 2, 1] # sx
		Q[nx, 1, 2]  = -Q[nx-1, 2, 2]
		Q[nx, 1, 3]  = -Q[nx-1, 2, 3]
		Q[nx, 1, 4]  =  Q[nx-1, 2, 4]
		# right-top corner
		Q[nx, ny, 1] =  Q[nx-1, ny-1, 1] # sx
		Q[nx, ny, 2] = -Q[nx-1, ny-1, 2]
		Q[nx, ny, 3] = -Q[nx-1, ny-1, 3]
		Q[nx, ny, 4] =  Q[nx-1, ny-1, 4]
	end

	return nothing
end # BC for the dambreak test case =#
