function Boundary_conditions!(Q, QL, QR, p)
	nx = p.xpoints
	ny = p.ypoints

	# QR here is only needed for consistency with the other functions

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
			Q[i, j, 1] = Q[i+1, j, 1] 	# H
			Q[i, j, 2] = QL[2] 			# qx
			Q[i, j, 3] = Q[i+1, j, 3] 	# qy	# potrebbe essere di mettere -Q[3,i,j]
			Q[i, j, 4] = QL[4] 			# Q[4, i+1, j] # η
        else                  # bordo destro i=nx (escl. angoli)
            i = nx; j = idx - 2*nx - ny + 7			# [nx, 2] -> [nx, ny-2]
			# Right free outflow (x = lx)
			Q[i, j, 1] = Q[i-1, j, 1] 	# H	a valle posso/devo impostare l'altezza dell'acqua
			Q[i, j, 2] = Q[i-1, j, 2] 	# qx
			Q[i, j, 3] = Q[i-1, j, 3] 	# qy
			Q[i, j, 4] = Q[i-1, j, 4]	# η 
		end		
		# @cuprintln("idx = $idx => (i, j) = ($i, $j)")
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

	#= @inbounds if (i ≤ nx && j ≤ ny)	
		if (i==1)
			# Left fixed discharge (x = 0)
			Q[1, i, j] = Q[1, i+1, j] 	# H
			Q[2, i, j] = QL[2] 			# qx
			Q[3, i, j] = Q[3, i+1, j] 	# qy	# potrebbe essere di mettere -Q[3,i,j]
			Q[4, i, j] = QL[4] 			# Q[4, i+1, j] # η
		elseif (i==nx)
			# Right free outflow (x = lx)
			Q[1, i, j] = Q[1, i-1, j] 	# H	a valle posso/devo impostare l'altezza dell'acqua
			Q[2, i, j] = Q[2, i-1, j] 	# qx
			Q[3, i, j] = Q[3, i-1, j] 	# qy
			Q[4, i, j] = Q[4, i-1, j]	# η 
		end
		if (j==1)
			# Bottom wall (y = 0)
			Q[1, i, j] =  Q[1, i, j+1] # H
			Q[2, i, j] =  Q[2, i, j+1] # qx
			Q[3, i, j] = -Q[3, i, j+1] # qy
			Q[4, i, j] =  Q[4, i, j+1] # η
		elseif (j==ny)
			# Top wall (y = ly)
			Q[1, i, j] =  Q[1, i, j-1] # H
			Q[2, i, j] =  Q[2, i, j-1] # qx
			Q[3, i, j] = -Q[3, i, j-1] # qy
			Q[4, i, j] =  Q[4, i, j-1] # η
		end
	end # =#
	return nothing
end # BC for the conical dune test case 

function BC_x!(Q, QL, QR, p)
	nx = p.xpoints
	ny = p.ypoints

	# QR here is only needed for consistency with the other functions

	i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y

	#
	@inbounds if (i ≤ nx && j ≤ ny)	
		if (i==1)
			# Left fixed discharge (x = 0)
			Q[1, i, j] = QL[1] # H
			Q[2, i, j] = QL[2] # qx
			Q[3, i, j] = QL[3] # qy
			Q[4, i, j] = QL[4] # η
		elseif (i==nx)
			# Right free outflow (x = lx)
			Q[1, i, j] = QR[1] # H
			Q[2, i, j] = QR[2] # qx
			Q[3, i, j] = QR[3] # qy
			Q[4, i, j] = QR[4] # η
		end
	end
	return nothing
end

function BC_y!(Q, QL, QR, p)
	nx = p.xpoints
	ny = p.ypoints

	# QR here is only needed for consistency with the other functions

	i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y

	#
	@inbounds if (i ≤ nx && j ≤ ny)	
		if (j==1)
			# Bottom wall (y = 0)
			Q[1, i, j] =  Q[1, i, j+1] # H
			Q[2, i, j] =  Q[2, i, j+1] # qx
			Q[3, i, j] = -Q[3, i, j+1] # qy
			Q[4, i, j] =  Q[4, i, j+1] # η
		elseif (j==ny)
			# Top wall (y = ly)
			Q[1, i, j] =  Q[1, i, j-1] # H
			Q[2, i, j] =  Q[2, i, j-1] # qx
			Q[3, i, j] = -Q[3, i, j-1] # qy
			Q[4, i, j] =  Q[4, i, j-1] # η
		end
	end
	return nothing
end
#=

	@inbounds if (i ≤ nx && j ≤ ny)
		Q[1, 1, j] = QL[1]
		Q[2, 1, j] = QL[2]
		Q[3, 1, j] = QL[3]
		Q[4, 1, j] = QL[4]
	
		Q[1, nx, j] = QR[1]
		Q[2, nx, j] = QR[2]
		Q[3, nx, j] = QR[3]
		Q[4, nx, j] = QR[4]
	
		Q[1, i, 1] =  Q[1, i, 2]
		Q[2, i, 1] =  Q[2, i, 2]
		Q[3, i, 1] = -Q[3, i, 2]
		Q[4, i, 1] =  Q[4, i, 2]
	
		Q[1, i, ny] =  Q[1, i, nx-1]
		Q[2, i, ny] =  Q[2, i, nx-1]
		Q[3, i, ny] = -Q[3, i, nx-1]
		Q[4, i, ny] =  Q[4, i, nx-1]			
	end
	=#