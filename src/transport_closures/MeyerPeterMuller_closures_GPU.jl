@inline function qsfun(D, qx, qy, qabs, p)
	Sfabs_qabs = qabs ≥ 1.e-12 ? friction(D, qabs, p.Manning) : 0.0
	Sfx = Sfabs_qabs * qx
	Sfy = Sfabs_qabs * qy

	θ = D * sqrt(Sfx^2 + Sfy^2) * p._ΔDs			# Shields parameter 

	# p.m_MeyerPeterMuller = 1.5 = 1.0 + 0.5

	# Ψ = A * θ^m										# Einstein parameter
	Δθ = θ - p.Critical_shields
	qs = θ > p.Critical_shields ? p.A_MeyerPeterMuller * Δθ * sqrt(Δθ) * p.sqrtgΔDscuboverPorosity : 0.0
	return qs, θ
end

@inline function local_slope_correction(qx, qy, qabs, lsx, lsy, θ, p)
	θ ≤ 1.e-12 && return 0.0, 0.0, 0.0, 0.0

	cosγq = qx/qabs
	sinγq = qy/qabs

	# tan(γd) = -r/sqrt(θ) * (∂η/∂x, ∂η/∂y) . (-sin(γq), cos(γq))
	tanγd = -p.rcoefficient/sqrt(θ) * (-lsx*sinγq + lsy*cosγq)

	inv = 1/ sqrt(1 + tanγd*tanγd)
	cosγd, sinγd = inv, tanγd*inv
	
	return cosγq, sinγq, cosγd, sinγd
end

# version with scalars instead of Q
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
	qs, θ  = qsfun(D, qx, qy, qabs, p)
	cosγq, sinγq, cosγd, sinγd = local_slope_correction(qx, qy, qabs, ls1, ls2, θ, p)

	# sin(γq + γd) = (sinγq*cosγd + cosγq*sinγd)

	qsy = qs*(sinγq*cosγd + cosγq*sinγd)
	return qsy
end

# =============================================================================
# Meyer-Peter & Müller: derivate analitiche di qsx e qsy
# =============================================================================
#
# MODELLO FISICO (dal documento, sezione 3.2.1 e 3.1.1):
#
#   friction:  |Sf|/|q| = n^2 * |q| / D^(10/3)         [Manning]
#   θ = D * |Sf| * _ΔDs = n^2 * qabs^2 * _ΔDs / D^(7/3)
#   qs = A * (θ - θcr)^(3/2) * C,   se θ > θcr  (C = sqrtgΔDscuboverPorosity)
#
#   Slope correction (Siviglia et al. 2013):
#   P      = lsy*qx - lsx*qy                    (scalato per qabs, vedi sotto)
#   tanγd  = -r/sqrt(θ) * P / qabs              (P/qabs = -lsx*sinγq + lsy*cosγq)
#   cosγd  = 1/sqrt(1 + tanγd^2)
#   sinγd  = tanγd * cosγd
#
#   qsx = qs * (cosγq*cosγd - sinγq*sinγd)
#   qsy = qs * (sinγq*cosγd + cosγq*sinγd)
#
# VARIABILI INTERMEDIE (tutte funzioni di D, qx, qy, lsx, lsy):
#
#   qabs2 = qx^2 + qy^2
#   qabs  = sqrt(qabs2)
#   θ     = K * qabs2 / D^(7/3),   K = n^2 * _ΔDs
#   Δθ    = θ - θcr
#   qs    = A * Δθ^(3/2) * C       (se Δθ > 0, altrimenti 0 → ∂ = 0)
#
#   cosγq = qx / qabs
#   sinγq = qy / qabs
#   P     = lsy*qx - lsx*qy        (numeratore di P/qabs)
#   tanγd = -r * P / (qabs * sqrt(θ))
#   M2    = 1 + tanγd^2
#   cosγd = 1/sqrt(M2)
#   sinγd = tanγd * cosγd
#
# DERIVATE DI θ (usate ovunque):
#   ∂θ/∂D  = -(7/3) * θ / D
#   ∂θ/∂qx = 2 * θ * qx / qabs2
#   ∂θ/∂qy = 2 * θ * qy / qabs2
#
# DERIVATE DI qs:
#   dqs/dθ = (3/2) * A * C * sqrt(Δθ)
#   ∂qs/∂D  = dqs_dθ * ∂θ/∂D  = -(7/2) * A*C*sqrt(Δθ) * θ/D
#   ∂qs/∂qx = dqs_dθ * ∂θ/∂qx =  3 * A*C*sqrt(Δθ) * θ*qx / qabs2
#   ∂qs/∂qy = dqs_dθ * ∂θ/∂qy =  3 * A*C*sqrt(Δθ) * θ*qy / qabs2
#
# DERIVATE DI tanγd = -r*P/(qabs*sqrt(θ)):
#   Scriviamo tanγd = -r * P * (qabs * sqrt(θ))^(-1)
#
#   ∂(tanγd)/∂D:
#     P e qabs non dipendono da D.
#     ∂(1/(qabs*sqrt(θ)))/∂D = -1/(qabs) * (1/2) * θ^(-3/2) * ∂θ/∂D
#                             = -1/(qabs) * (1/2) * θ^(-3/2) * (-7/3 * θ/D)
#                             = 7/(6*D*qabs*sqrt(θ))
#     => ∂tanγd/∂D = -r*P * 7/(6*D*qabs*sqrt(θ))
#                  = (7/6) * tanγd / D   [perché tanγd = -r*P/(qabs*sqrt(θ))]
#     SEGNO: tanγd = -r*P/(...), quindi ∂tanγd/∂D = -r*P * 7/(6D*qabs*sqrt(θ))
#                                                  = 7*tanγd/(6*D) ... attenzione al segno!
#     Riscriviamo esplicitamente:
#     ∂tanγd/∂D = 7/(6*D) * tanγd
#
#   ∂(tanγd)/∂qx:
#     Usando la regola del prodotto su f = P, g = 1/(qabs*sqrt(θ)):
#     ∂P/∂qx = lsy
#     ∂(1/(qabs*sqrt(θ)))/∂qx:
#       = ∂(1/qabs)/∂qx * 1/sqrt(θ) + 1/qabs * ∂(1/sqrt(θ))/∂qx
#       = (-qx/qabs^3) * 1/sqrt(θ) + 1/qabs * (-qx/(sqrt(θ)*qabs^2))  [usando ∂θ/∂qx=2θqx/qabs2]
#       = -qx/sqrt(θ) * [1/qabs^3 + 1/qabs^3]
#       = -2*qx / (qabs^3 * sqrt(θ))
#     => ∂tanγd/∂qx = -r * [lsy / (qabs*sqrt(θ)) + P * (-2*qx)/(qabs^3*sqrt(θ))]
#                   = -r/(qabs*sqrt(θ)) * [lsy - 2*P*qx/qabs^2]
#                   = tanγd * [2*qx/qabs^2 - lsy*qabs/P]   ... meglio non fattorizzare cosi
#     Forma finale usata nel codice:
#     ∂tanγd/∂qx = -r / (qabs*sqrt(θ)) * [lsy - 2*P*qx/qabs^2]
#
#   ∂(tanγd)/∂qy:
#     ∂P/∂qy = -lsx
#     ∂(1/(qabs*sqrt(θ)))/∂qy = -2*qy/(qabs^3*sqrt(θ))  [simmetrico a qx]
#     => ∂tanγd/∂qy = -r / (qabs*sqrt(θ)) * [-lsx - 2*P*qy/qabs^2]
#                   = r / (qabs*sqrt(θ)) * [lsx + 2*P*qy/qabs^2]
#
# DERIVATE DI cosγd, sinγd:
#   M2 = 1 + tanγd^2,  cosγd = M2^(-1/2),  sinγd = tanγd * cosγd
#   ∂cosγd/∂X = -tanγd * cosγd^3 * ∂tanγd/∂X   [dalla regola della catena su M2^(-1/2)]
#             = -sinγd * cosγd^2 * ∂tanγd/∂X
#   ∂sinγd/∂X = cosγd^3 * ∂tanγd/∂X            [dalla regola della catena su tanγd*cosγd]
#
# DERIVATE DEGLI ANGOLI IDRICI (solo per derivate in qx, qy):
#   cosγq = qx/qabs,  sinγq = qy/qabs
#   ∂cosγq/∂qx =  qy^2 / qabs^3
#   ∂cosγq/∂qy = -qx*qy / qabs^3
#   ∂sinγq/∂qx = -qx*qy / qabs^3
#   ∂sinγq/∂qy =  qx^2 / qabs^3
#
# COMBINAZIONI ANGOLARI:
#   Cx = cosγq*cosγd - sinγq*sinγd   (usata in qsx)
#   Cy = sinγq*cosγd + cosγq*sinγd   (usata in qsy)
#
#   ∂Cx/∂D = cosγq*∂cosγd/∂D - sinγq*∂sinγd/∂D
#           = (cosγq*(-sinγd) - sinγq)*cosγd^2 * ∂tanγd/∂D
#           = -(sinγq + cosγq*sinγd) * cosγd^2 * ∂tanγd/∂D
#           = -Cy * cosγd^2 * ∂tanγd/∂D
#
#   ∂Cy/∂D = sinγq*∂cosγd/∂D + cosγq*∂sinγd/∂D
#           = (sinγq*(-sinγd) + cosγq) * cosγd^2 * ∂tanγd/∂D
#           = (cosγq - sinγq*sinγd) * cosγd^2 * ∂tanγd/∂D
#           = Cx * cosγd^2 * ∂tanγd/∂D
#
#   Per ∂Cx/∂qx, ∂Cx/∂qy entra anche la derivata di cosγq, sinγq:
#   ∂Cx/∂qx = (∂cosγq/∂qx)*cosγd - (∂sinγq/∂qx)*sinγd - Cy*cosγd^2*(∂tanγd/∂qx)
#            = (qy^2*cosγd + qx*qy*sinγd)/qabs^3 - Cy*cosγd^2*(∂tanγd/∂qx)
#
#   ∂Cx/∂qy = (∂cosγq/∂qy)*cosγd - (∂sinγq/∂qy)*sinγd - Cy*cosγd^2*(∂tanγd/∂qy)
#            = (-qx*qy*cosγd - qx^2*sinγd)/qabs^3 - Cy*cosγd^2*(∂tanγd/∂qy)
#            = -qx*(qy*cosγd + qx*sinγd)/qabs^3   - Cy*cosγd^2*(∂tanγd/∂qy)
#
#   ∂Cy/∂qx = (∂sinγq/∂qx)*cosγd + (∂cosγq/∂qx)*sinγd + Cx*cosγd^2*(∂tanγd/∂qx)
#            = (-qx*qy*cosγd + qy^2*sinγd)/qabs^3 + Cx*cosγd^2*(∂tanγd/∂qx)
#            = qy*(-qx*cosγd + qy*sinγd)/qabs^3   + Cx*cosγd^2*(∂tanγd/∂qx)
#
#   ∂Cy/∂qy = (∂sinγq/∂qy)*cosγd + (∂cosγq/∂qy)*sinγd + Cx*cosγd^2*(∂tanγd/∂qy)
#            = (qx^2*cosγd - qx*qy*sinγd)/qabs^3  + Cx*cosγd^2*(∂tanγd/∂qy)
#            = qx*(qx*cosγd - qy*sinγd)/qabs^3    + Cx*cosγd^2*(∂tanγd/∂qy)
#
# RISULTATI FINALI:
#   ∂qsx/∂D  = (∂qs/∂D)*Cx  + qs*∂Cx/∂D
#   ∂qsx/∂qx = (∂qs/∂qx)*Cx + qs*∂Cx/∂qx
#   ∂qsx/∂qy = (∂qs/∂qy)*Cx + qs*∂Cx/∂qy
#   (e simmetrici per qsy con Cy)
# =============================================================================

# Nota su ψi,η = -ψi,H (eq. 3.33 del documento): questa proprietà è automaticamente
# verificata perché θ dipende da D = H - η, quindi ∂θ/∂H = ∂θ/∂D = -∂θ/∂η.

# --- Funzione principale: calcola tutte e 6 le derivate in una sola chiamata ---
# Restituisce (∂qsx/∂H, ∂qsx/∂qx, ∂qsx/∂qy, ∂qsy/∂H, ∂qsy/∂qx, ∂qsy/∂qy)
# Nota: ∂/∂H = ∂/∂D perché D = H - η con η fisso nel punto di Gauss.
@inline function analytical_derivatives_MPM(D::Float64, qx::Float64, qy::Float64,
                                         lsx::Float64, lsy::Float64, p)

    # --- Grandezze cinematiche base ---
    qabs2 = muladd(qx, qx, qy*qy)          # qx^2 + qy^2
    qabs  = sqrt(qabs2)
    _qabs  = 1.0 / qabs
    _qabs2 = _qabs * _qabs
    _qabs3 = _qabs2 * _qabs

    # --- Shields parameter ---
    # θ = n^2 * _ΔDs * qabs^2 / D^(7/3)
    # Riutilizziamo la funzione friction già inline:
    #   friction(D, qabs, n) = qabs * n^2 / D^(10/3)
    # => Sfabs_qabs = friction(D, qabs, n)
    # => θ = D * Sfabs_qabs * qabs * _ΔDs
    Sfabs_qabs = qabs ≥ 1.0e-12 ? friction(D, qabs, p.Manning) : 0.0
    θ  = D * Sfabs_qabs * qabs * p._ΔDs
    Δθ = θ - p.Critical_shields

    # Caso non erodibile: tutte le derivate sono zero
    if Δθ ≤ 0.0
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    end

    sqrtΔθ = sqrt(Δθ)
    AC     = p.A_MeyerPeterMuller * p.sqrtgΔDscuboverPorosity
    qs     = AC * Δθ * sqrtΔθ                       # A*C*(Δθ)^(3/2)
    dqs_dθ = 1.5 * AC * sqrtΔθ                      # (3/2)*A*C*sqrt(Δθ)

    # --- Derivate di θ rispetto a D, qx, qy ---
    # ∂θ/∂D  = -7/3 * θ/D
    # ∂θ/∂qx =  2*θ*qx/qabs^2
    # ∂θ/∂qy =  2*θ*qy/qabs^2
    _D       = 1.0 / D
    dθ_dD    = -2.3333333333333335 * θ * _D         # -7/3
    dθ_dqx   =  2.0 * θ * qx * _qabs2
    dθ_dqy   =  2.0 * θ * qy * _qabs2

    # --- Derivate di qs ---
    dqs_dD   = dqs_dθ * dθ_dD
    dqs_dqx  = dqs_dθ * dθ_dqx
    dqs_dqy  = dqs_dθ * dθ_dqy

    # --- Angoli idraulici ---
    cosγq = qx * _qabs
    sinγq = qy * _qabs

    # --- Slope correction ---
    # P_unscaled = lsy*qx - lsx*qy   (numeratore di P = (-lsx*sinγq + lsy*cosγq)*qabs/qabs = P)
    # tanγd = -r * P_unscaled / (qabs^2 * sqrt(θ))   poiché P/qabs = P_unscaled/qabs^2
    # Dal codice: tanγd = -r/sqrt(θ) * (-lsx*sinγq + lsy*cosγq)
    #                   = -r/sqrt(θ) * (lsy*qx - lsx*qy)/qabs
    #                   = -r*(lsy*qx - lsx*qy) / (qabs*sqrt(θ))
    sqrtθ  = sqrt(θ)
    P      = muladd(lsy, qx, -lsx*qy)               # lsy*qx - lsx*qy
    tanγd  = -p.rcoefficient * P / (qabs * sqrtθ)

    M2     = muladd(tanγd, tanγd, 1.0)              # 1 + tanγd^2
    cosγd  = 1.0 / sqrt(M2)
    sinγd  = tanγd * cosγd
    cosγd2 = cosγd * cosγd                          # cosγd^2, usato nelle derivate

    # --- Combinazioni angolari ---
    Cx = muladd(cosγq, cosγd, -sinγq*sinγd)         # cosγq*cosγd - sinγq*sinγd
    Cy = muladd(sinγq, cosγd,  cosγq*sinγd)         # sinγq*cosγd + cosγq*sinγd

    # --- Derivate di tanγd ---
    # ∂tanγd/∂D = 7/6 * tanγd / D
    #   Derivazione: tanγd = -r*P/(qabs*sqrt(θ)), P e qabs costanti in D
    #   ∂(1/sqrt(θ))/∂D = -(1/2)*θ^(-3/2)*∂θ/∂D = -(1/2)*θ^(-3/2)*(-7/3*θ/D) = 7/(6*D*sqrt(θ))
    #   ∂tanγd/∂D = -r*P/qabs * 7/(6*D*sqrt(θ)) = 7/6 * tanγd / D
    dtanγd_dD  = 1.1666666666666667 * tanγd * _D   # 7/6

    # ∂tanγd/∂qx = -r/(qabs*sqrt(θ)) * [lsy - 2*P*qx/qabs^2]
    #   Derivazione:
    #   ∂(P/qabs)/∂qx = ∂((lsy*qx-lsx*qy)/qabs)/∂qx
    #                 = lsy/qabs - (lsy*qx-lsx*qy)*qx/qabs^3
    #                 = lsy/qabs - P*qx/qabs^3
    #   ∂(1/sqrt(θ))/∂qx = -qx/(sqrt(θ)*qabs^2)
    #   ∂tanγd/∂qx = -r*[∂(P/qabs)/∂qx*(1/sqrt(θ)) + (P/qabs)*∂(1/sqrt(θ))/∂qx]
    #              = -r*[(lsy/qabs - P*qx/qabs^3)/sqrt(θ) - P*qx/(qabs^3*sqrt(θ))]
    #              = -r/(qabs*sqrt(θ)) * [lsy - 2*P*qx/qabs^2]
    _qabs_sqrtθ = 1.0 / (qabs * sqrtθ)
    dtanγd_dqx = -p.rcoefficient * _qabs_sqrtθ * muladd(-2.0*P*_qabs2, qx, lsy)
    dtanγd_dqy =  p.rcoefficient * _qabs_sqrtθ * muladd( 2.0*P*_qabs2, qy, lsx)
    # Nota: ∂tanγd/∂qy = r/(qabs*sqrt(θ)) * [lsx + 2*P*qy/qabs^2]
    #   (cambio segno sia di ∂P/∂qy = -lsx, sia di ∂(1/sqrt(θ))/∂qy = -qy/(...))

    # --- Derivate di Cx e Cy rispetto a D ---
    # Solo tanγd dipende da D (cosγq, sinγq non dipendono da D)
    # ∂Cy/∂D =  Cx * cosγd^2 * dtanγd_dD
    # ∂Cx/∂D = -Cy * cosγd^2 * dtanγd_dD
    dCy_dD =  Cx * cosγd2 * dtanγd_dD
    dCx_dD = -Cy * cosγd2 * dtanγd_dD

    # --- Derivate di Cx e Cy rispetto a qx ---
    # ∂cosγq/∂qx =  qy^2/qabs^3,  ∂sinγq/∂qx = -qx*qy/qabs^3
    dcosγq_dqx =  qy*qy * _qabs3
    dsinγq_dqx = -qx*qy * _qabs3
    # ∂Cx/∂qx = dcosγq_dqx*cosγd - dsinγq_dqx*sinγd - Cy*cosγd^2*dtanγd_dqx
    dCx_dqx = muladd(dcosγq_dqx, cosγd, muladd(-dsinγq_dqx, sinγd,
                     -Cy * cosγd2 * dtanγd_dqx))
    # ∂Cy/∂qx = dsinγq_dqx*cosγd + dcosγq_dqx*sinγd + Cx*cosγd^2*dtanγd_dqx
    dCy_dqx = muladd(dsinγq_dqx, cosγd, muladd(dcosγq_dqx, sinγd,
                      Cx * cosγd2 * dtanγd_dqx))

    # --- Derivate di Cx e Cy rispetto a qy ---
    # ∂cosγq/∂qy = -qx*qy/qabs^3,  ∂sinγq/∂qy = qx^2/qabs^3
    dcosγq_dqy = -qx*qy * _qabs3
    dsinγq_dqy =  qx*qx * _qabs3
    dCx_dqy = muladd(dcosγq_dqy, cosγd, muladd(-dsinγq_dqy, sinγd,
                     -Cy * cosγd2 * dtanγd_dqy))
    dCy_dqy = muladd(dsinγq_dqy, cosγd, muladd(dcosγq_dqy, sinγd,
                      Cx * cosγd2 * dtanγd_dqy))

    # --- Derivate finali: prodotto qs * angolo ---
    # ∂qsx/∂H  = dqs_dD * Cx + qs * dCx_dD
    # ∂qsx/∂qx = dqs_dqx * Cx + qs * dCx_dqx
    # ∂qsx/∂qy = dqs_dqy * Cx + qs * dCx_dqy
    # (e simmetrico per qsy con Cy)
    ψx_H  = muladd(dqs_dD,  Cx, qs * dCx_dD)
    ψx_qx = muladd(dqs_dqx, Cx, qs * dCx_dqx)
    ψx_qy = muladd(dqs_dqy, Cx, qs * dCx_dqy)

    ψy_H  = muladd(dqs_dD,  Cy, qs * dCy_dD)
    ψy_qx = muladd(dqs_dqx, Cy, qs * dCy_dqx)
    ψy_qy = muladd(dqs_dqy, Cy, qs * dCy_dqy)

    return ψx_H, ψx_qx, ψx_qy, ψy_H, ψy_qx, ψy_qy
end

# Wrapper per compatibilità con l'interfaccia finite_derivatives_qsx/qsy
# usata in x_flux! e y_flux!
@inline function derivatives_qsx(D::Float64, qx::Float64, qy::Float64,
                                          lsx::Float64, lsy::Float64, p)
    ψx_H, ψx_qx, ψx_qy, _, _, _ = analytical_derivatives_MPM(D, qx, qy, lsx, lsy, p)
    return ψx_H, ψx_qx, ψx_qy
end

@inline function derivatives_qsy(D::Float64, qx::Float64, qy::Float64,
                                          lsx::Float64, lsy::Float64, p)
    _, _, _, ψy_H, ψy_qx, ψy_qy = analytical_derivatives_MPM(D, qx, qy, lsx, lsy, p)
    return ψy_H, ψy_qx, ψy_qy
end

# Versione ottimizzata per x_flux! che calcola entrambe le direzioni in una sola
# chiamata (evita di chiamare finite_derivatives_MPM due volte per punto di Gauss)
# Da usare dentro x_flux! e y_flux! sostituendo le due chiamate separate con:
#   ψx_H, ψx_qx, ψx_qy, ψy_H, ψy_qx, ψy_qy = finite_derivatives_MPM(D, qx, qy, ls1, ls2, p)
