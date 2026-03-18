@inline function qsxfun(D, qx, qy, ls1, ls2, p)
	A = p.A_Grass
	# m = p.m_Grass (= 3)

	qabs2 = (qx*qx + qy*qy)

	result = A* qx * qabs2 / (D*D*D)
	return result
end

@inline function qsyfun(D, qx, qy, ls1, ls2, p)
	A = p.A_Grass
	# m = p.m_Grass

	qabs2 = (qx*qx + qy*qy)

	result = A* qy * qabs2 / (D*D*D)
	return result
end

# =============================================================================
# Grass: derivate analitiche di qsx e qsy
# =============================================================================
#
# MODELLO FISICO (Grass 1981):
#
#   qsx = A * qx * (qx² + qy²) / D³
#   qsy = A * qy * (qx² + qy²) / D³
#
#   con m = 3 (hardcoded), A = p.A_Grass
#   Nota: nessuna slope correction, nessuna soglia critica → derivate sempre definite
#         (salvo D = 0, ma il kernel opera su celle bagnate).
#
# VARIABILI INTERMEDIE:
#
#   qabs2 = qx² + qy²
#   _D3   = 1 / D³
#   B     = A * qabs2 * _D3     (= A * qabs2 / D³,  fattore comune)
#
#   qsx   = B * qx
#   qsy   = B * qy
#
# DERIVATE (tutte analitiche, zero allocazioni, zero branches):
#
#   ∂qsx/∂D  = -3/D * qsx  = -3 * B * qx / D
#   ∂qsx/∂qx = A * (3*qx² + qy²) / D³  = B * (2*qx²/qabs2 + 1)   ← forma alternativa
#            = A/D³ * (qabs2 + 2*qx²)                              ← forma usata sotto
#   ∂qsx/∂qy = A * 2*qx*qy / D³  = B * 2*qx*qy / qabs2
#
#   ∂qsy/∂D  = -3/D * qsy  = -3 * B * qy / D
#   ∂qsy/∂qx = ∂qsx/∂qy   (simmetria del jacobiano)
#   ∂qsy/∂qy = A * (qx² + 3*qy²) / D³ = B * (2*qy²/qabs2 + 1)
#            = A/D³ * (qabs2 + 2*qy²)
#
# NOTA su ∂/∂H vs ∂/∂D:
#   D = H - η  con η fisso nel punto di Gauss  →  ∂/∂H = ∂/∂D
#   Quindi ψx_H = ∂qsx/∂H = ∂qsx/∂D  (e stesso per ψy_H).
#   La proprietà ψi,η = -ψi,H (eq. 3.33) è automaticamente verificata.
#
# =============================================================================

# --- Funzione principale: calcola tutte e 6 le derivate in una sola chiamata ---
# Restituisce (∂qsx/∂H, ∂qsx/∂qx, ∂qsx/∂qy, ∂qsy/∂H, ∂qsy/∂qx, ∂qsy/∂qy)
@inline function analytical_derivatives_Grass(D::Float64, qx::Float64, qy::Float64,
                                               ls1::Float64, ls2::Float64, p)

    A      = p.A_Grass

    # --- Grandezze base ---
    qabs2  = muladd(qx, qx, qy*qy)          # qx² + qy²
    _D     = 1.0 / D
    _D3    = _D * _D * _D                    # 1/D³
    B      = A * qabs2 * _D3                 # A*(qx²+qy²)/D³  (fattore comune)
    _3_D   = -3.0 * _D                       # -3/D  (usato nelle derivate in D)

    # qsx e qsy (riusati nelle ∂/∂D senza ricalcolo)
    qsx    = B * qx
    qsy    = B * qy

    # --- ∂/∂D  (= ∂/∂H) ---
    # ∂qsx/∂D = -3/D * qsx
    # ∂qsy/∂D = -3/D * qsy
    ψx_H   = _3_D * qsx
    ψy_H   = _3_D * qsy

    # --- ∂/∂qx, ∂/∂qy ---
    # A/D³ = B/qabs2  →  evita una divisione ridondante
    # ∂qsx/∂qx = A/D³ * (qabs2 + 2*qx²) = B * (1 + 2*qx²/qabs2)
    # ∂qsx/∂qy = A/D³ * 2*qx*qy         = B * 2*qx*qy/qabs2
    # ∂qsy/∂qx = ∂qsx/∂qy               (simmetria)
    # ∂qsy/∂qy = A/D³ * (qabs2 + 2*qy²) = B * (1 + 2*qy²/qabs2)
    _qabs2 = 1.0 / qabs2
    qx2    = qx * qx
    qy2    = qy * qy
    two_B  = 2.0 * B * _qabs2               # 2*A*qabs2 / (D³*qabs2) = 2A/D³  (prefactor)

    ψx_qx  = muladd(two_B, qx2, B)          # B + 2*B*qx²/qabs2  = A*(qabs2+2qx²)/D³
    ψx_qy  = two_B * (qx * qy)              # 2*A*qx*qy/D³       (= ψy_qx per simmetria)
    ψy_qx  = ψx_qy
    ψy_qy  = muladd(two_B, qy2, B)          # B + 2*B*qy²/qabs2  = A*(qabs2+2qy²)/D³

    return ψx_H, ψx_qx, ψx_qy, ψy_H, ψy_qx, ψy_qy
end

# =============================================================================
# Wrapper per compatibilità con l'interfaccia usata in x_flux! e y_flux!
# Firma identica ai corrispondenti MPM (drop-in replacement).
# =============================================================================

@inline function derivatives_qsx(D::Float64, qx::Float64, qy::Float64,
                                  ls1::Float64, lsy::Float64, p)
    ψx_H, ψx_qx, ψx_qy, _, _, _ = analytical_derivatives_Grass(D, qx, qy, ls1, lsy, p)
    return ψx_H, ψx_qx, ψx_qy
end

@inline function derivatives_qsy(D::Float64, qx::Float64, qy::Float64,
                                  ls1::Float64, lsy::Float64, p)
    _, _, _, ψy_H, ψy_qx, ψy_qy = analytical_derivatives_Grass(D, qx, qy, ls1, lsy, p)
    return ψy_H, ψy_qx, ψy_qy
end

# =============================================================================
# Versione ottimizzata per x_flux! / y_flux!: calcola tutte e 6 in una chiamata.
# Evita di chiamare analytical_derivatives_Grass due volte per punto di Gauss.
# Uso:
#   ψx_H, ψx_qx, ψx_qy, ψy_H, ψy_qx, ψy_qy =
#       analytical_derivatives_Grass(D, qx, qy, ls1, ls2, p)
# =============================================================================
