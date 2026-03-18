#=
Engelund&Hansen closure for solid transport with correction due to gravity

	Ψ = 0.084 θ^2.5 = A*θ^m
	Ψ = qs/sqrt(g Δ D_s^3)
	qs = Ψ * sqrt(g Δ D_s^3)
	
	qs = 0.084 θ^2.5 * sqrt(g Δ D_s^3)
	θ  = D * sqrt(S_fx^2 + S_fy^2) / (Δ * D_s)
	Δ  = (ρ_s - ρ_w) / ρ_w
	
	ρ_s ∈ [2500, 3000] kg/m^3
	
	qsx/qsy = tan(γd + γq)
	
	tan(γq) = qy/qx
	
	tan(γd) = -r/sqrt(θ) * (∂η/∂x, ∂η/∂y) . (-sin(γq), cos(γq))
	tan(γd) = -r/sqrt(θ) * (-sin(γq) * ∂η/∂x + cos(γq) * ∂η/∂y)

=#

function qsfun(D, qx, qy, qabs, Q, p)	
	Sfabs_qabs = qabs ≥ 1.e-12 ? friction(D, qabs, p.Manning) : 0.0
	Sfx = Sfabs_qabs * qx
	Sfy = Sfabs_qabs * qy

	θ = D * sqrt(Sfx*Sfx + Sfy*Sfy) * p._ΔDs

	# p.m_EngelundHansen = 2.5 = 1.0 + 1.0 + 0.5

	# Ψ = A * θ^m										# Einstein parameter
	qs = p.A_EngelundHansen * θ * θ * sqrt(θ) * p.sqrtgΔDscuboverPorosity
	return qs, θ
end

function local_slope_correction(qx, qy, qabs, local_slopes, θ, p)
	r = p.rcoefficient

	θ ≤ 1.e-12 && return 0.0, 0.0, 0.0, 0.0

	cosγq = qx/qabs
	sinγq = qy/qabs

	# tan(γd) = -r/sqrt(θ) * (∂η/∂x, ∂η/∂y) . (-sin(γq), cos(γq))
	tanγd = -r/sqrt(θ) * (-local_slopes[1]*sinγq + local_slopes[2]*cosγq)

	inv = 1/ sqrt(1 + tanγd*tanγd)
	cosγd, sinγd = inv, tanγd*inv

	return cosγq, sinγq, cosγd, sinγd
end

@inline function qsxfun(D, qx, qy, ls1, ls2, p)
	qabs = sqrt(qx*qx + qy*qy)
	qs, θ  = qsfun(D, qx, qy, qabs, p)
	cosγq, sinγq, cosγd, sinγd = local_slope_correction(qx, qy, qabs, ls1, ls2, θ, p)

	# cos(γq + γd) = cosγq*cosγd - sinγq*sinγd

	qsx = qs*(cosγq*cosγd - sinγq*sinγd)
	return qsx
end

@inline function qsyfun(D, qx, qy, ls1, ls2, p)
	qabs = sqrt(qx*qx + qy*qy)
	qs, θ  = qsfun(D, qx, qy, qabs, Q, p)
	cosγq, sinγq, cosγd, sinγd = local_slope_correction(qx, qy, qabs, ls1, ls2, θ, p)

	# sin(γq + γd) = (sinγq*cosγd + cosγq*sinγd)

	qsy = qs*(sinγq*cosγd + cosγq*sinγd)
	return qsy
end
