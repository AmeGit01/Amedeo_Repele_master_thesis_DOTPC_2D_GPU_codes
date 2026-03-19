"""
	Function which assign Gaussian points and weight, based on the number of Gauss points selected.
	arguments: 
		- ngp		Int		-> 		number of Gaussian points
	returns:
		sgp, wgp			->		points, weights
"""
function gaussian_points(ngp::Int) 
	# s: point location
	# w: point weight
	if ngp == 1
		sgp = @SVector [0.5]
		wgp = @SVector [1.0]
	elseif ngp == 2
		sgp = @SVector [0.5 - sqrt(3) / 6, 0.5 + sqrt(3) / 6]
		wgp = @SVector [0.5, 0.5]
	elseif ngp == 3
		sgp = @SVector [0.5 - sqrt(15) / 10, 0.5, 0.5 + sqrt(15) / 10]
		wgp = @SVector [5 / 18, 8 / 18, 5 / 18]
	else
		error("Unsupported number of Gaussian points: $ngp")
	end
	return sgp, wgp
end

"""
	Function which solve efficiently a cubic equation of the form: x^3 + a1 x^2 + a2 x + a3 = 0
	arguments:
		- a1, a2, a3		Int			-> 		coefficients of the cubic equation
		- p					struct		-> 		parameters
	returns:
		Λ2, Λ3, Λ4			Int			-> 		roots of the cubic equation (eigenvalues)
"""
function cubic_roots(a1, a2, a3, p)
    un   = p.un       # 1/9
    ucq  = p.ucq      # 1/54
    ut   = p.ut       # 1/3

    Q    = (3*a2 - a1*a1) * un
    sqrtQ = sqrt(-Q)
    R    = (9*a1*a2 - 27*a3 - 2*a1*a1*a1) * ucq

    x    = R / (sqrtQ*sqrtQ*sqrtQ)
    θ    = atan(sqrt(1 - x*x), x)
    t    = θ * ut

    # ---- Ottimizzazione: 1 cos + 1 sin invece di 3 cos ----
    ct  = cos(t)
    st  = sin(t)
    half_ct  = 0.5 * ct
    rqtm_st  = 0.8660254037844387 * st   # √3/2, costante IEEE 754

    sqrtQ2 = 2.0 * sqrtQ
    uta1   = a1 * ut

    Λ2 = sqrtQ2 *  ct                         - uta1
    Λ3 = sqrtQ2 * (-half_ct - rqtm_st)        - uta1
    Λ4 = sqrtQ2 * (-half_ct + rqtm_st)        - uta1

    return Λ2::Float64, Λ3::Float64, Λ4::Float64
end

"""
	Kernel which performs the update of the states variable using fluctuations:
	arguments:
		- Q				size(nx, ny, 4)			-> 		CuArray, updated during the process, state variables
		- DLx 			size(nx-1, ny, 4) 		-> 		CuArray, input, left fluctuation
		- DRx 			size(nx-1, ny, 4)		-> 		CuArray, input, right fluctuation
		- DLx 			size(nx, ny-1, 4) 		-> 		CuArray, input, bottom fluctuation
		- DRx 			size(nx, ny-1, 4)		-> 		CuArray, input, top fluctuation
		- dtdx			Int						-> 		Int, input, precomputed scalars for updating
		- dtdy			Int						-> 		Int, input, precomputed scalars for updating
		- p				struct					-> 		Struct, input, parameters of the problem
"""
function update!(Q, DLx, DRx, DLy, DRy, dtdx, dtdy, p)
    nx = p.xpoints
    ny = p.ypoints
	
	i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    
	@inbounds if (i > 1 && i < nx) && (j > 1 && j < ny)
		divx = (DRx[i-1, j, 1] + DLx[i, j, 1])
		divy = (DRy[i, j-1, 1] + DLy[i, j, 1])
		Q[i, j, 1] -= dtdx * divx + dtdy * divy
		divx = (DRx[i-1, j, 2] + DLx[i, j, 2])
		divy = (DRy[i, j-1, 2] + DLy[i, j, 2])
		Q[i, j, 2] -= dtdx * divx + dtdy * divy
		divx = (DRx[i-1, j, 3] + DLx[i, j, 3])
		divy = (DRy[i, j-1, 3] + DLy[i, j, 3])
		Q[i, j, 3] -= dtdx * divx + dtdy * divy
		divx = (DRx[i-1, j, 4] + DLx[i, j, 4])
		divy = (DRy[i, j-1, 4] + DLy[i, j, 4])
		Q[i, j, 4] -= dtdx * divx + dtdy * divy
	end
	return nothing
end

"""
	Function used into the kernel compute_max_Λ! to reduce an array to its maximum
"""
@inline function atomic_max_f64!(arr::CuDeviceArray{Float64,1}, idx::Int, val::Float64)
    # CAS loop: portabile su sm_60+, ottimizzato dal compilatore su sm_90+
    ptr = pointer(arr, idx)
    assumed = Base.unsafe_load(ptr)
    while val > assumed
        old = CUDA.atomic_cas!(ptr, assumed, val)
        old == assumed && break
        assumed = old
    end
    return nothing
end

"""
	Kernel which reset the maximum eigenvalues to -Inf
	arguments:
		- λx		size(1, 1)		-> 		CuArray, updated
		- λy		size(1, 1)		-> 		CuArray, updated
"""
function reset_lambda!(λx, λy)
    # Un solo thread è sufficiente: sono array 1×1
    # Lanciato con blocks=1, threads=1
    λx[1] = Float64(-Inf)
    λy[1] = Float64(-Inf)
    return nothing
end

"""
	Function used inside the kernel x_flux!, it return the Axabs matrix already multiplied by the jump in the state for the general case.
	arguments:
		- u			Int		-> 		Int, input, x velocity
		- v			Int		-> 		Int, input, y velocity
		- c2 		Int		-> 		Int, input, celerity squared (gravity*D)
		- l2		Int		-> 		Int, input, λ2 eigenvalue
		- l3		Int		-> 		Int, input, λ3 eigenvalue
		- l4		Int		-> 		Int, input, λ4 eigenvalue
		- dH		Int		-> 		Int, input, ∂qsx/∂H 
		- dqx		Int		-> 		Int, input, ∂qsx/∂qx
		- dqy		Int		-> 		Int, input, ∂qsx/∂qy
		- den		Int		-> 		Int, input, ∂qsx/∂H + (1 + ∂qsx/∂qx)*u + v*∂qsx/∂qy
		- dHij  	Int		-> 		Int, input, Hr - Hl
		- dqxij 	Int		-> 		Int, input, qxr - qxl
		- dqyij 	Int		-> 		Int, input, qyr - qyl
		- dηij  	Int		-> 		Int, input, ηr - ηl
	returns: 
		res1::Float64, res2::Float64, res3::Float64, res4::Float64		-> 		components of the matrix multiplication Axabs[4x4] * jump[4x1]
"""
@inline function Axabsmatvec(u, v, c2, l2, l3, l4, dH, dqx, dqy, den, dHij, dqxij, dqyij, dηij)

    # ------------------------------------------------------------------ setup
    _c2    = 1/c2
    _den   = 1/den
    Δl34   = l3-l4;   Δl23 = l2-l3;   Δl24 = l2-l4
    _den1  = 1/(Δl23*Δl24*Δl34)
    _den2  = 1/(Δl23*Δl24)
    _den3  = 1/(Δl23*Δl34)
    _den4  = 1/(Δl24*(-Δl34))
    uq     = u*u
    Δl2u   = l2-u;   Δl2uq = Δl2u*Δl2u
    Δl3u   = l3-u;   Δl3uq = Δl3u*Δl3u
    Δl4u   = l4-u;   Δl4uq = Δl4u*Δl4u
    uabs   = abs(u)
    l2abs  = abs(l2);   l3abs = abs(l3);   l4abs = abs(l4)
    dqx1   = 1 + dqx
    dqx1uq = dqx1*uq
    num31  = dqy*u*v
    num21  = _c2*_den1
    num22  = _c2*_den2
    num23  = _c2*_den3
    num24  = _c2*_den4
    num27  = dH + dqx1*u            # dH + u + dqx*u  (usato in col1 e col3)
    num28  = dqy*v*uabs              # dqy*v*|u|       (usato in col1 e col4)
    c2den  = c2*den

    # pesi pre-scalati: sostituiscono il ./den finale di v2
    wH  = dHij  * _den
    wQx = dqxij * _den
    wQy = dqyij * _den
    wη  = dηij  * _den

    F2   = dH*(l3*l4-uq) + u*(-dqx1uq + dqy*l4*v - 2*num31 + l3*(l4+dqx*l4+dqy*v))
    F3   = dH*(l2*l4-uq) + u*(-dqx1uq + dqy*l4*v - 2*num31 + l2*(l4+dqx*l4+dqy*v))
    F4   = dH*(l2*l3-uq) + u*(-dqx1uq + dqy*l3*v - 2*num31 + l2*(l3+dqx*l3+dqy*v))
    A2l2 = (c2den+F2)*l2abs;   A3l3 = (c2den+F3)*l3abs;   A4l4 = (c2den+F4)*l4abs

    res1 = wH * (Δl34*Δl2uq*A2l2 - Δl24*Δl3uq*A3l3 + Δl23*Δl4uq*A4l4) * num21
    res2 = wH * ((l2*A2l2)*_den2 - (l3*A3l3)*_den3 - (l4*A4l4)*_den4 + u*num28)
    res3 = wH * v * ((A2l2)*_den2 - (A3l3)*_den3 - (A4l4)*_den4 - num27*uabs)
    res4 = wH * ((-c2+Δl2uq)*A2l2*num22 + (c2-Δl3uq)*A3l3*num23 + (c2-Δl4uq)*A4l4*num24 - num28)

	F2l2 = F2*l2abs;   F3l3 = F3*l3abs;   F4l4 = F4*l4abs

    res1 = muladd(wη, (-Δl34*Δl2uq*F2l2 + Δl24*Δl3uq*F3l3 - Δl23*Δl4uq*F4l4)*num21,  res1)
    res2 = muladd(wη,  (-l2*F2l2)*_den2 + (l3*F3l3)*_den3 + (l4*F4l4)*_den4 - dqy*u*v*uabs, res2)
    res3 = muladd(wη,  v*((-F2l2)*_den2 + (F3l3)*_den3 + (F4l4)*_den4 + num27*uabs),   res3)
    res4 = muladd(wη,  (c2-Δl2uq)*F2l2*num22 - (c2-Δl3uq)*F3l3*num23 - (c2-Δl4uq)*F4l4*num24 + num28, res4)

	n6l2 = (l3+l4-2*u)*l2abs;   n5l3 = (l2+l4-2*u)*l3abs;   n7l4 = (l2+l3-2*u)*l4abs

    res1 = muladd(wQx, den*(-Δl34*Δl2uq*n6l2 + Δl24*Δl3uq*n5l3 - Δl23*Δl4uq*n7l4)*num21,        res1)
    res2 = muladd(wQx, den*(-l2*Δl34*n6l2    + l3*Δl24*n5l3     - Δl23*l4*n7l4)*_den1,            res2)
    res3 = muladd(wQx, den*v*(-Δl34*n6l2     + Δl24*n5l3         - Δl23*n7l4)*_den1,               res3)
    res4 = muladd(wQx, den*(Δl34*(c2-Δl2uq)*n6l2 - Δl24*(c2-Δl3uq)*n5l3 + Δl23*(c2-Δl4uq)*n7l4)*num21, res4)

	p2 = Δl3u*(l4-u)*l2abs;   p3 = Δl2u*(u-l4)*l3abs;   p4 = Δl2u*(u-l3)*l4abs
    s13 = dqy*Δl2u*(u-l3)*(u-l4)

    res1 = muladd(wQy, s13*(Δl34*Δl2u*l2abs - Δl24*Δl3u*l3abs + Δl23*Δl4u*l4abs)*num21, res1)
    res2 = muladd(wQy, dqy*((l2*p2)*_den2 + (l3*p3)*_den3 + (l4*p4)*_den4 - u*uabs),    res2)
    res3 = muladd(wQy, dqy*((p2*v)*_den2  + (p3*v)*_den3  + (p4*v)*_den4) + num27*uabs,  res3)
    res4 = muladd(wQy, dqy*((-c2+Δl2uq)*p2*num22 + (-c2+Δl3uq)*p3*num23 + (-c2+Δl4uq)*p4*num24 + uabs), res4)

    return res1::Float64, res2::Float64, res3::Float64, res4::Float64
end

"""
	Function used inside the kernel x_flux!, it return the Axabs matrix already multiplied by the jump in the state for the den==0 case.
	arguments:
		- v			Int		-> 		Int, input, y velocity
		- c2 		Int		-> 		Int, input, celerity squared (gravity*D)
		- l2		Int		-> 		Int, input, λ2 eigenvalue
		- l3		Int		-> 		Int, input, λ3 eigenvalue
		- l4		Int		-> 		Int, input, λ4 eigenvalue
		- dHij  	Int		-> 		Int, input, Hr - Hl
		- dqxij 	Int		-> 		Int, input, qxr - qxl
		- dqyij 	Int		-> 		Int, input, qyr - qyl
		- dηij  	Int		-> 		Int, input, ηr - ηl
	returns: 
		res1::Float64, res2::Float64, res3::Float64, res4::Float64		-> 		components of the matrix multiplication Axabs[4x4] * jump[4x1]
"""
@inline function Axabsnodematvec(v, c2, l2, l3, l4, dHij, dqxij, dηij)
    _c2    = 1/c2
    Δl34   = l3-l4;   Δl23 = l2-l3;   Δl24 = l2-l4
    _den1  = 1/(Δl23*Δl24*Δl34)
    l2abs  = abs(l2);   l3abs = abs(l3);   l4abs = abs(l4)
    num1   = c2 + l2*l4
    num2   = c2 + l2*l3
    num3   = c2 + l3*l4
    l2q    = l2*l2;   l3q = l3*l3;   l4q = l4*l4
    num4   = c2 - l2q
    num5   = c2 - l3q
    num6   = c2 - l4q
    Δl34q  = l3q-l4q;   Δl24q = l2q-l4q;   Δl23q = l2q-l3q
    num21  = _c2*_den1

    # ---- colonna 1 × dHij ----
    # P3 = Δl34*num3*l2abs, P1 = Δl24*num1*l3abs, P2 = Δl23*num2*l4abs
    P3 = Δl34*num3*l2abs;   P1 = Δl24*num1*l3abs;   P2 = Δl23*num2*l4abs

    res1 = dHij * (l2q*P3 - l3q*P1 + l4q*P2) * num21
    res2 = dHij * (l2*P3  - l3*P1  + l4*P2)  * _den1
    res3 = dHij * v * (P3 - P1 + P2) * _den1
    res4 = dHij * (-num4*P3 + num5*P1 - num6*P2) * num21
    # P3/P1/P2 → rilasciati

    # ---- colonna 2 × dqxij ----
    # Q2 = (-Δl34q)*l2abs, Q3 = Δl24q*l3abs, Q4 = (-Δl23q)*l4abs
    Q2 = (-Δl34q)*l2abs;   Q3 = Δl24q*l3abs;   Q4 = (-Δl23q)*l4abs

    res1 = muladd(dqxij, (l2q*Q2 + l3q*Q3 + l4q*Q4)*num21,       res1)
    res2 = muladd(dqxij, (l2*Q2  + l3*Q3  + l4*Q4)*_den1,         res2)
    res3 = muladd(dqxij, v*(Q2   + Q3     + Q4)*_den1,             res3)
    res4 = muladd(dqxij, (-num4*Q2 - num5*Q3 - num6*Q4)*num21,    res4)
    # Q2/Q3/Q4 → rilasciati

    # ---- colonna 4 × dηij ----
    # R2 = (-Δl34)*l2abs, R3 = Δl24*l3abs, R4 = (-Δl23)*l4abs
    l234 = l2*l3*l4
    R2 = (-Δl34)*l2abs;   R3 = Δl24*l3abs;   R4 = (-Δl23)*l4abs

    res1 = muladd(dηij, l234*(l2*R2 + l3*R3 + l4*R4)*num21,                              res1)
    res2 = muladd(dηij, l234*(R2 + R3 + R4)*_den1,                                        res2)
    res3 = muladd(dηij, v*(l3*l4*R2 + l2*l4*R3 + l2*l3*R4)*_den1,                       res3)
    res4 = muladd(dηij, -(num4*l3*l4*R2 + l2*num5*l4*R3 + l2*l3*num6*R4)*num21,         res4)
    # R2/R3/R4 → rilasciati

    return res1::Float64, res2::Float64, res3::Float64, res4::Float64
end


"""
	Function used inside the kernel x_flux!, it return the Ayabs matrix already multiplied by the jump in the state for the general case.
	arguments:
		- u			Int		-> 		Int, input, x velocity
		- v			Int		-> 		Int, input, y velocity
		- c2 		Int		-> 		Int, input, celerity squared (gravity*D)
		- l2		Int		-> 		Int, input, λ2 eigenvalue
		- l3		Int		-> 		Int, input, λ3 eigenvalue
		- l4		Int		-> 		Int, input, λ4 eigenvalue
		- dH		Int		-> 		Int, input, ∂qsy/∂H 
		- dqx		Int		-> 		Int, input, ∂qsy/∂qx
		- dqy		Int		-> 		Int, input, ∂qsy/∂qy
		- den		Int		-> 		Int, input, ∂qsx/∂H + (1 + ∂qsy/∂qy)*v + u*∂qsy/∂qx
		- dHij  	Int		-> 		Int, input, Ht - Hb
		- dqxij 	Int		-> 		Int, input, qxt - qxb
		- dqyij 	Int		-> 		Int, input, qyt - qyb
		- dηij  	Int		-> 		Int, input, ηt - ηb
	returns: 
		res1::Float64, res2::Float64, res3::Float64, res4::Float64		-> 		components of the matrix multiplication Ayabs[4x4] * jump[4x1]
"""
@inline function Ayabsmatvec(u, v, c2, l2, l3, l4, dH, dqx, dqy, den, dHij, dqxij, dqyij, dηij)
    # ------------------------------------------------------------------ setup
    _c2    = 1/c2
    _den   = 1/den
    Δl34   = l3-l4;   Δl23 = l2-l3;   Δl24 = l2-l4
    _den1  = 1/(Δl23*Δl24*Δl34)
    _den2  = 1/(Δl23*Δl24)
    _den3  = 1/(Δl23*Δl34)
    _den4  = 1/(Δl24*(-Δl34))
    vq     = v*v
    vc     = vq*v
    Δl2v   = l2-v;   Δl2vq = Δl2v*Δl2v
    Δl3v   = l3-v;   Δl3vq = Δl3v*Δl3v
    Δl4v   = l4-v;   Δl4vq = Δl4v*Δl4v
    vabs   = abs(v)
    l2abs  = abs(l2);   l3abs = abs(l3);   l4abs = abs(l4)
    dqy1   = 1 + dqy
    dqy1vc = dqy1*vc                        # (1+dqy)*v³
    c2den  = c2*den
    dqxu   = dqx*u
    num1   = l4 + dqy*l4 + dqxu             # l4*(1+dqy) + dqx*u
    num3   = l3 + dqy*l3 + dqxu             # l3*(1+dqy) + dqx*u
    num5   = l3*l4 - vq
    num6   = l2*l4 - vq
    num7   = l4 - 2*v
    num8   = l3 + l4 - 2*v
    num4   = l2 + l4 - 2*v
    numE   = dH + dqy1*v                    # dH + v + dqy*v  (usato in col1 e col2 e col4)
    dqxuvabs = dqxu*vabs
    num12  = _c2*_den1
    num13  = _c2*_den2
    num14  = _c2*_den3
    num15  = _c2*_den4
    # termini base colonne 1 e 4 (da Ayabsfun_v2 refactored)
    num9   = c2den + l3*num1*v + dqxu*num7*v - dqy1vc + dH*num5
    numB   = c2den + l2*num1*v + dqxu*num7*v - dqy1vc + dH*num6
    num11  = l2*num3*v + dqxu*(l3-2*v)*v - dqy1vc + dH*(l2*l3-vq)
    numC   = num9  - c2den                  # = l3*num1*v + dqxu*num7*v - dqy1vc + dH*num5
    numD   = numB  - c2den                  # = l2*num1*v + dqxu*num7*v - dqy1vc + dH*num6

    # pesi pre-scalati
    wH  = dHij  * _den
    wQx = dqxij * _den
    wQy = dqyij * _den
    wη  = dηij  * _den

    # ------------------------------------------------------------ colonna 1 × wH
    # termini pesati: Ek*|lk| = (c2den+Gk)*|lk|  (col1 usa E, col4 usa G)
    # num9 = E2, numB = E3; num11 = G4 → E4 = c2den+num11
    num9_l2  = num9  * l2abs              # E2*l2abs
    numB_l3  = numB  * l3abs              # E3*l3abs
    E4l4     = (c2den + num11) * l4abs    # E4*l4abs

    res1 = wH * (Δl34*Δl2vq*num9_l2 - Δl24*Δl3vq*numB_l3 + Δl23*Δl4vq*E4l4) * num12
    res2 = wH * u * ((num9_l2)*_den2 - (numB_l3)*_den3 - (E4l4)*_den4 - numE*vabs)
    res3 = wH * ((l2*num9_l2)*_den2 - (l3*numB_l3)*_den3 - (l4*E4l4)*_den4 + dqxu*v*vabs)
    res4 = wH * ((-c2+Δl2vq)*num9_l2*num13 + (c2-Δl3vq)*numB_l3*num14 + (c2-Δl4vq)*E4l4*num15 - dqxuvabs)
    # num9_l2/numB_l3/E4l4 → rilasciati

    # ------------------------------------------------------------ colonna 4 × wη
    # col4 usa Gk = Ek - c2den: numC=G2, numD=G3, num11=G4
    numC_l2  = numC * l2abs    # G2*l2abs
    numD_l3  = numD * l3abs    # G3*l3abs
    G4l4     = num11 * l4abs   # G4*l4abs

    res1 = muladd(wη, (-Δl34*Δl2vq*numC_l2 + Δl24*Δl3vq*numD_l3 - Δl23*Δl4vq*G4l4)*num12,    res1)
    res2 = muladd(wη, u*((-numC_l2)*_den2 + (numD_l3)*_den3 + (G4l4)*_den4 + numE*vabs),        res2)
    res3 = muladd(wη, (-l2*numC_l2)*_den2 + (l3*numD_l3)*_den3 + (l4*G4l4)*_den4 - dqxu*v*vabs, res3)
    res4 = muladd(wη, (c2-Δl2vq)*numC_l2*num13 + (-c2+Δl3vq)*numD_l3*num14 + (-c2+Δl4vq)*G4l4*num15 + dqxuvabs, res4)
    # numC_l2/numD_l3/G4l4 → rilasciati

    # ------------------------------------------------------------ colonna 2 × wQx
    # 3 pesi: qk = Δlmv*Δlnv*|lk|
    q2 = Δl3v*Δl4v*l2abs;   q3 = Δl2v*(v-l4)*l3abs;   q4 = Δl2v*(v-l3)*l4abs
    s12 = dqx*Δl2v*(v-l3)*(v-l4)           # fattore scalare riga 1

    res1 = muladd(wQx, s12*(Δl34*Δl2v*l2abs - Δl24*Δl3v*l3abs + Δl23*Δl4v*l4abs)*num12, res1)
    res2 = muladd(wQx, dqxu*(q2*_den2 + q3*_den3 + q4*_den4) + numE*vabs,                res2)
    res3 = muladd(wQx, dqx*((l2*q2)*_den2 + (l3*q3)*_den3 + (l4*q4)*_den4 - v*vabs),    res3)
    res4 = muladd(wQx, dqx*((-c2+Δl2vq)*q2*num13 + (-c2+Δl3vq)*q3*num14 + (-c2+Δl4vq)*q4*num15 + vabs), res4)
    # q2/q3/q4 → rilasciati

    # ------------------------------------------------------------ colonna 3 × wQy
    # 3 pesi: mk = (li+lj-2v)*|lk|  (colonna *den di Ay)
    m8l2 = num8*l2abs;   m4l3 = num4*l3abs;   m9l4 = (l2+l3-2*v)*l4abs

    res1 = muladd(wQy, den*(-Δl34*Δl2vq*m8l2 + Δl24*Δl3vq*m4l3 - Δl23*Δl4vq*m9l4)*num12,          res1)
    res2 = muladd(wQy, den*u*(-Δl34*m8l2 + Δl24*m4l3 - Δl23*m9l4)*_den1,                            res2)
    res3 = muladd(wQy, den*(-l2*Δl34*m8l2 + l3*Δl24*m4l3 - Δl23*l4*m9l4)*_den1,                    res3)
    res4 = muladd(wQy, den*(Δl34*(c2-Δl2vq)*m8l2 - Δl24*(c2-Δl3vq)*m4l3 + Δl23*(c2-Δl4vq)*m9l4)*num12, res4)
    # m8l2/m4l3/m9l4 → rilasciati

    return res1::Float64, res2::Float64, res3::Float64, res4::Float64
end

"""
	Function used inside the kernel x_flux!, it return the Ayabs matrix already multiplied by the jump in the state for the den==0 case.
	arguments:
		- u			Int		-> 		Int, input, x velocity
		- c2 		Int		-> 		Int, input, celerity squared (gravity*D)
		- l2		Int		-> 		Int, input, λ2 eigenvalue
		- l3		Int		-> 		Int, input, λ3 eigenvalue
		- l4		Int		-> 		Int, input, λ4 eigenvalue
		- dHij  	Int		-> 		Int, input, Ht - Hb
		- dqxij 	Int		-> 		Int, input, qxt - qxb
		- dqyij 	Int		-> 		Int, input, qyt - qyb
		- dηij  	Int		-> 		Int, input, ηt - ηb
	returns: 
		res1::Float64, res2::Float64, res3::Float64, res4::Float64		-> 		components of the matrix multiplication Ayabs[4x4] * jump[4x1]
"""
@inline function Ayabsnodematvec(u, c2, l2, l3, l4, dHij, dqyij, dηij)
    _c2    = 1/c2
    Δl34   = l3-l4;   Δl23 = l2-l3;   Δl24 = l2-l4
    _den1  = 1/(Δl23*Δl24*Δl34)
    l2abs  = abs(l2);   l3abs = abs(l3);   l4abs = abs(l4)
    num1   = c2 + l3*l4
    num2   = c2 + l2*l3
    num3   = c2 + l2*l4
    l2q    = l2*l2;   l3q = l3*l3;   l4q = l4*l4
    num4   = c2 - l2q
    num5   = c2 - l3q
    num6   = c2 - l4q
    Δl34q  = l3q-l4q;   Δl24q = l2q-l4q;   Δl23q = l2q-l3q
    num21  = _c2*_den1

    # ---- colonna 1 × dHij ----
    # M1 = Δl34*num1*l2abs, M3 = Δl24*num3*l3abs, M2 = Δl23*num2*l4abs
    M1 = Δl34*num1*l2abs;   M3 = Δl24*num3*l3abs;   M2 = Δl23*num2*l4abs

    res1 = dHij * (l2q*M1 - l3q*M3 + l4q*M2) * num21
    res2 = dHij * u * (M1 - M3 + M2) * _den1
    res3 = dHij * (l2*M1  - l3*M3  + l4*M2)  * _den1
    res4 = dHij * (-num4*M1 + num5*M3 - num6*M2) * num21
    # M1/M3/M2 → rilasciati

    # ---- colonna 3 × dqyij ----
    # Q2 = (-Δl34q)*l2abs, Q3 = Δl24q*l3abs, Q4 = (-Δl23q)*l4abs
    Q2 = (-Δl34q)*l2abs;   Q3 = Δl24q*l3abs;   Q4 = (-Δl23q)*l4abs

    res1 = muladd(dqyij, (l2q*Q2 + l3q*Q3 + l4q*Q4)*num21,       res1)
    res2 = muladd(dqyij, u*(Q2   + Q3     + Q4)*_den1,           res2)
    res3 = muladd(dqyij, (l2*Q2  + l3*Q3  + l4*Q4)*_den1,        res3)
    res4 = muladd(dqyij, (-num4*Q2 - num5*Q3 - num6*Q4)*num21,   res4)
    # Q2/Q3/Q4 → rilasciati

    # ---- colonna 4 × dηij ----
    # R2 = (-Δl34)*l2abs, R3 = Δl24*l3abs, R4 = (-Δl23)*l4abs
    l234 = l2*l3*l4
    R2 = (-Δl34)*l2abs;   R3 = Δl24*l3abs;   R4 = (-Δl23)*l4abs

    res1 = muladd(dηij, l234*(l2*R2 + l3*R3 + l4*R4)*num21,                              res1)
    res2 = muladd(dηij, u*(l3*l4*R2 + l2*l4*R3 + l2*l3*R4)*_den1,                       res2)
    res3 = muladd(dηij, l234*(R2 + R3 + R4)*_den1,                                        res3)
    res4 = muladd(dηij, -(num4*l3*l4*R2 + l2*num5*l4*R3 + l2*l3*num6*R4)*num21,         res4)
    # R2/R3/R4 → rilasciati

    return res1::Float64, res2::Float64, res3::Float64, res4::Float64
end

"""
	Fucntion which compute the matrix multiplication of the right hand side of source terms solution.
	arguments:
		- D 		Int		-> 		Int, input, Water Depth
		- qx		Int		-> 		Int, input, x discharge
		- qy		Int		-> 		Int, input, y discharge
		- q2		Int		-> 		Int, input, absolute value of discharge squared (qx^2 + qy^2)
		- dt		Int		-> 		Int, input, time step size
		- n 		Int		-> 		Int, input, Manning coefficient
		- g 		Int		-> 		Int, input, gravity constant
"""
function RKS(D, qx, qy, q2, dt, n, g)
	# q2 	= (qx*qx + qy*qy)
	q	= sqrt(q2)
	n2	= n*n
	# qx2 = qx*qx
	# qy2 = qy*qy
	Dst = D*D*cbrt(D)
	num = g *n2 *q2
	_den = 1.0/(Dst * q + dt *g *n2 *(q2 + qx*qx + qy*qy))
	num_den = num * _den
	# The repeated expressions can be further optimized.

	RKS2 = -num_den * qx
	RKS3 = -num_den * qy

	return RKS2, RKS3
end

"""
	Kernel which perform a matrix copy
"""
function mat_copy!(A, B, p)
	nx = p.xpoints
    ny = p.ypoints
	# copy of a matrix, needed for convergence phase of conical dune evolution test case
	
	i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y

	# @inbounds if (i ≥ 1 && i ≤ nx) && (j ≥ 1 && j ≤ ny)
	@inbounds if (i ≤ nx && j ≤ ny)
		for k ∈ 1:4
			A[i, j, k] = B[i, j, k]
		end
	end

	return nothing
end

"""
	Kernel which compute a pointwise difference between matrices
"""
function conv_criteria!(A, B, C, p)
	nx = p.xpoints
    ny = p.ypoints
	# same as mat_copy!, but it perform differences

	i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
	j = (blockIdx().y - 1) * blockDim().y + threadIdx().y

	# @inbounds if (i ≥ 1 && i ≤ nx) && (j ≥ 1 && j ≤ ny)
	@inbounds if (i ≤ nx && j ≤ ny)
		for k ∈ 1:4
			A[i, j, k] = B[i, j, k] - C[i, j, k]
		end
	end
	return nothing
end
