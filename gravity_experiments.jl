# 2D AXISYMMETRIC CORE-COLLAPSE SUPERNOVA SIMULATION PLAN (used AI to make a plan from my notes)
#
# PHASE 1: PHYSICS FOUNDATION
# Model:    Solve Euler Equations in 2D Cylindrical coordinates (r, z).
# State:    Track Density, Momentum (r, z, phi), and Total Energy per cell.
# Sources:  Aksenov & ALCAR (Conservation laws), CHIMERA (Geometric source terms).
#
# PHASE 2: GRID & MEMORY
# Structure: Use StructArrays for HPC memory efficiency.
# Bounds:    Reflective boundary at center (r=0), Outflow at edges (Vacuum).
# Sources:   CHIMERA (Grid structure), CCSNe Thesis (Ghost cell handling).
#
# PHASE 3: SOLVER ENGINE (GODUNOV METHOD)
# Step 1:    Reconstruction using PLM (Piecewise Linear) + Minmod limiter. (Ref: ALCAR)
# Step 2:    Flux calculation using HLLC solver to keep interfaces sharp. (Ref: Thesis)
# Step 3:    Time stepping using SSP-RK2 for stability. (Ref: Aksenov)
#
# PHASE 4: THE "SUPERNOVA" PHYSICS
# EOS:       Hybrid Equation of State. Starts soft, becomes stiff at nuclear
#            density to trigger the "Core Bounce." (Ref: CCSNe Thesis)
# Gravity:   Monopole approximation (Sum of spherical mass). (Ref: CHIMERA)
# Neutrinos: "Lightbulb" approximation. Simple heating term behind the shock
#            to drive turbulence. (Ref: ALCAR/Budge)
#
# PHASE 5: EXECUTION
# Tech:      CUDA.jl for GPU acceleration.
# Visuals:   Plot Entropy to see SASI ("Mushroom Cloud") instabilities.

# ==============================================================================
# 1. DEPENDENCIES
# ==============================================================================
using StaticArrays   # Essential for fast, stack-allocated small vectors
using LinearAlgebra  # Standard linear algebra support
using Printf         # For formatted output
using Plots          # For visualization
using Dates          # Required for timestamps
using CairoMakie

# ==============================================================================
# --Phase 1--
# 2. PHYSICAL CONSTANTS (In CGS)
# ==============================================================================
const G_cgs       = 6.674e-8  # Gravitational constant [cm^3 g^-1 s^-2]
const M_sun_cgs   = 1.989e33  # Solar mass [g]
const R_core_cgs  = 1.0e8     # Iron core radius - 1000 km [cm]

# ==============================================================================
# 3. CODE UNITS (Normalization)
# We normalize so G=1, M=1, R=1 to avoid floating point underflow/overflow.
# ==============================================================================
const UNIT_DENSITY = M_sun_cgs / (R_core_cgs^3)
println("UNIT DENSITY = ",UNIT_DENSITY)
const UNIT_VELOCITY = sqrt(G_cgs * M_sun_cgs / R_core_cgs)
println("UNIT VELOCITY = ",UNIT_VELOCITY)
const UNIT_TIME    = R_core_cgs / UNIT_VELOCITY
println("UNIT TIME = ",UNIT_TIME)
# Note: Energy Density units are Force/Area = Mass*Length/Time^2 / Length^2 = Mass/(Length*Time^2)
# UNIT_DENSITY * UNIT_VELOCITY^2 = (Mass/Length^3) * (Length^2/Time^2) = Mass/(Length*Time^2)
# So yes, UNIT_ENERGY is correct without the 0.5 factor.
const UNIT_ENERGY  = UNIT_DENSITY * UNIT_VELOCITY^2 
println("UNIT ENERGY = ",UNIT_ENERGY)

# -- LOGGING UNITS --
println("--- UNIT SYSTEM ---")
println("Unit Velocity: $(UNIT_VELOCITY/1e5) km/s") # Expect ~10,000 km/s
println("Unit Time:     $(UNIT_TIME) s")           # Expect ~0.08 s
println("-------------------")

# The State Vector U = [ρ, ρv_r, ρv_z, ρv_φ, E]
# Using SVector (StaticVector) is crucial for performance in Julia on CPU/GPU
const StateVec = SVector{5, Float64}

# ==============================================================================
# 4. GRID STRUCTURE
# ==============================================================================
struct HydroGrid
    Nr::Int         # Number of ACTIVE radial cells
    Nz::Int         # Number of ACTIVE vertical cells
    ng::Int         # Number of Ghost cells (we use 2 for 2nd order reconstruction)
    
    dr::Float64     # Radial spacing
    dz::Float64     # Vertical spacing
    
    r_centers::Vector{Float64} # Coordinate of cell centers
    z_centers::Vector{Float64}
    
    # Pre-calculated cell volumes (Cylindrical: V = 2πr * dr * dz)
    volumes::Matrix{Float64}
end

function create_grid(Nr, Nz, R_max, Z_max)
    # -- Sanity Checks --
    @assert Nr > 10 "Grid too coarse in R (Nr must be > 10)"
    @assert Nz > 10 "Grid too coarse in Z (Nz must be > 10)"
    @assert R_max > 0 "Physical domain R_max must be positive"
    
    ng = 2 # Two ghost cells per boundary
    
    # Physical grid spacing
    dr = R_max / Nr
    dz = Z_max / Nz
    
    # Total array size includes ghost cells on BOTH sides
    Nr_total = Nr + 2*ng
    Nz_total = Nz + 2*ng
    
    # 1. Generate Radial Centers
    # We use a cell-centered grid. The first active cell (index ng+1) is at r = dr/2.
    # This cleverly avoids placing a node exactly at r=0 (coordinate singularity).
    # Ghost cells (indices 1..ng) will have negative r coordinates.
    r_centers = [ (i - ng - 0.5) * dr for i in 1:Nr_total ]
    
    # 2. Generate Vertical Centers
    # We center the domain at Z=0.
    # Indices 1..ng are the "bottom" ghost cells.
    # Indices (Nz+ng+1)..(Nz+2ng) are the "top" ghost cells.
    z_centers = [ (j - ng - 0.5) * dz - Z_max/2 for j in 1:Nz_total ]
    
    # 3. Pre-compute Volumes
    # Geometric Volume of a cylindrical shell: V = π(r_out^2 - r_in^2) * dz
    # With r_out = r + dr/2 and r_in = r - dr/2, this simplifies EXACTLY to:
    # V = 2 * π * r * dr * dz
    volumes = zeros(Nr_total, Nz_total)
    for j in 1:Nz_total, i in 1:Nr_total
        r_abs = abs(r_centers[i]) # Use absolute r for ghost cells to keep volume positive
        volumes[i, j] = 2 * π * r_abs * dr * dz
    end
    
    # Assert volume is physically positive
    @assert all(volumes .> 0.0) "Found non-positive cell volumes!"
    
    return HydroGrid(Nr, Nz, ng, dr, dz, r_centers, z_centers, volumes)
end

# ==============================================================================
# 5. INITIAL CONDITIONS
# ==============================================================================
function initialize_simulation(grid::HydroGrid)
    Nr_tot = length(grid.r_centers)
    Nz_tot = length(grid.z_centers)
    
    # Create the main data array
    U = Matrix{StateVec}(undef, Nr_tot, Nz_tot)
    
    # Physics Parameters for the Star
    ρ_central = 10.0   # Code units
    scale_length = 0.5 
    γ = 1.3333         
    K = 0.4            
    
    for j in 1:Nz_tot
        for i in 1:Nr_tot
            r = grid.r_centers[i]
            z = grid.z_centers[j]
            
            dist = sqrt(r^2 + z^2)
            
            # 1. Density Profile
            ρ = ρ_central / (1 + (dist/scale_length)^2)^1.5 + 1e-6
            
            # 2. Pressure
            P = K * ρ^γ
            
            # 3. Velocities (Collapse with Noise)
            # We add a tiny random perturbation (1%) to seed instabilities
            noise_amplitude = 0.01 
            v_r = 0.0 + noise_amplitude * (rand() - 0.5)
            v_z = 0.0 + noise_amplitude * (rand() - 0.5)
            v_φ = 0.0 
            
            # 4. Total Energy
            ε = P / (γ - 1.0)
            KE = 0.5 * ρ * (v_r^2 + v_z^2 + v_φ^2)
            E_total = ε + KE
            
            U[i, j] = StateVec(ρ, ρ*v_r, ρ*v_z, ρ*v_φ, E_total)
        end
    end
    
    # We use a lambda function (u -> ...) to check inside every SVector
    if any(u -> any(isnan, u), U)
        error("Initialization created NaNs!")
    end
    if any(u -> any(isinf, u), U)
        error("Initialization created Infs!")
    end
    
    return U
end

# ==============================================================================
# --Phase 2--
# BOUNDARY CONDITIONS
# ==============================================================================
function apply_boundary_conditions!(U, grid)
    # 1. Setup Indices
    # The "Active" grid (excluding ghost cells) starts at ng+1 and ends at ng+Nr
    Nr, Nz = grid.Nr, grid.Nz
    ng = grid.ng
    
    i_start = ng + 1        # First active radial cell
    i_end   = ng + Nr       # Last active radial cell
    
    j_start = ng + 1        # First active vertical cell
    j_end   = ng + Nz       # Last active vertical cell

    # Get total dimensions for safety checks
    N_r_tot = size(U, 1)
    N_z_tot = size(U, 2)

    # --------------------------------------------------------------------------
    # LEFT BOUNDARY (r = 0): REFLECTIVE / AXISYMMETRIC
    # --------------------------------------------------------------------------
    # We iterate over every vertical row (j)
    # Note: We iterate over the full Z range (including Z ghost cells) to cover corners
    for j in 1:N_z_tot
        for g in 1:ng
            # The active cell we are mirroring (counting forward from start)
            active_idx = i_start + (g - 1)
            # The ghost cell we are filling (counting backward from start)
            ghost_idx  = i_start - g
            
            # Safety Check
            if checkbounds(Bool, U, active_idx, j) && checkbounds(Bool, U, ghost_idx, j)
                U_active = U[active_idx, j]
                
                # MIRROR STATE:
                # Density -> Copied (Symmetric)
                # Radial Velocity -> FLIPPED (Anti-symmetric, prevents flow across r=0)
                # Vertical Velocity -> Copied (Symmetric, flow runs parallel to axis)
                # Angular Velocity -> Copied (Symmetric, rotating cylinder)
                # Energy -> Copied
                
                U[ghost_idx, j] = StateVec(
                    U_active[1],      # ρ
                    -U_active[2],     # -ρv_r  <-- CRITICAL FLIP
                    U_active[3],      # ρv_z
                    U_active[4],      # ρv_φ
                    U_active[5]       # E
                )
            end
        end
    end

    # --------------------------------------------------------------------------
    # RIGHT BOUNDARY (r = R_max): OUTFLOW (Zero Gradient)
    # --------------------------------------------------------------------------
    for j in 1:N_z_tot
        for g in 1:ng
            # Copy the last active cell into the ghost zones
            # This allows shocks to leave the grid without reflecting back
            if checkbounds(Bool, U, i_end + g, j)
                U[i_end + g, j] = U[i_end, j]
            end
        end
    end

    # --------------------------------------------------------------------------
    # BOTTOM BOUNDARY (z = -Z_max): OUTFLOW
    # --------------------------------------------------------------------------
    # We iterate over every radial column (i) including the R ghost cells we just filled!
    for i in 1:N_r_tot
        for g in 1:ng
            # Copy bottom active cell to ghost
            if checkbounds(Bool, U, i, j_start - g)
                U[i, j_start - g] = U[i, j_start]
            end
        end
    end

    # --------------------------------------------------------------------------
    # TOP BOUNDARY (z = +Z_max): OUTFLOW
    # --------------------------------------------------------------------------
    for i in 1:N_r_tot
        for g in 1:ng
            # Copy top active cell to ghost
            if checkbounds(Bool, U, i, j_end + g)
                U[i, j_end + g] = U[i, j_end]
            end
        end
    end
end

# ==============================================================================
# HYBRID EQUATION OF STATE (EOS)
# ==============================================================================
# Transition density for the stiffening of the core
const RHO_NUC = 2000.0  # Code Units. (Real ~ 2e14 g/cm^3)
const GAMMA_1 = 1.3333  # Relativistic leptons (Collapse Phase)
const GAMMA_2 = 2.5     # Stiff Nuclear Matter (Bounce Phase)

# Returns: (Pressure, Sound Speed)
function equation_of_state(ρ, internal_E)
    # 1. Decide Stiffness based on density
    # NOTE: A hard "if" creates a kink (discontinuity) in sound speed.
    # For a simple test, this is fine. For high-precision, use a blending function.
    if ρ < RHO_NUC
        γ = GAMMA_1
    else
        γ = GAMMA_2
    end
    
    # 2. Calculate Pressure: P = (γ - 1) * ε
    # SAFETY: Internal Energy can become slightly negative due to numerical error 
    # (E_total - Kinetic). We clamp it to a tiny positive number.
    ε_safe = max(internal_E, 1e-15) 
    
    P = (γ - 1.0) * ε_safe
    
    # 3. Calculate Sound Speed: cs = sqrt(γ * P / ρ)
    # SAFETY: Add epsilon to denominator to avoid div-by-zero
    cs = sqrt(γ * P / (ρ + 1e-20))
    
    return P, cs
end

# Helper to recover primitive variables (Density, Velocity, Pressure) from Conservative U
# U = [ρ, ρv_r, ρv_z, ρv_φ, E]
function conservative_to_primitive(U::StateVec)
    ρ    = U[1]
    inv_ρ = 1.0 / (ρ + 1e-20) # Safety
    
    v_r  = U[2] * inv_ρ
    v_z  = U[3] * inv_ρ
    v_φ  = U[4] * inv_ρ
    
    E    = U[5]
    
    # Internal Energy = Total Energy - Kinetic Energy
    KE = 0.5 * ρ * (v_r^2 + v_z^2 + v_φ^2)
    ε  = E - KE
    
    P, cs = equation_of_state(ρ, ε)
    
    return ρ, v_r, v_z, v_φ, P, cs
end

# ==============================================================================
# --PHASE 3: SOLVER ENGINE--
# (PART 1: RECONSTRUCTION & PRIMITIVE HELPERS)
# ==============================================================================

# 1. HELPER: Conserved (U) -> Primitive (W)
# W = [ρ, v_r, v_z, v_φ, P]
function get_primitive(U::StateVec)
    ρ = U[1]
    
    # VACUUM SAFETY:
    # If density is unphysical, return a safe "floor" state immediately.
    if ρ <= 1e-10 
        return SVector{5, Float64}(1e-10, 0.0, 0.0, 0.0, 1e-10)
    end

    inv_ρ = 1.0 / ρ
    v_r = U[2] * inv_ρ
    v_z = U[3] * inv_ρ
    v_φ = U[4] * inv_ρ
    
    # Calculate Internal Energy Density (ε)
    kinetic = 0.5 * ρ * (v_r^2 + v_z^2 + v_φ^2)
    internal_E = U[5] - kinetic
    
    # FLOOR INTERNAL ENERGY
    # Numerical errors can drive this negative in high-mach flows.
    if internal_E < 1e-10; internal_E = 1e-10; end
    
    # ASK THE EOS FOR PRESSURE
    P, _ = equation_of_state(ρ, internal_E)
    
    return SVector{5, Float64}(ρ, v_r, v_z, v_φ, P)
end

# 2. HELPER: Primitive (W) -> Conserved (U)
# We need to turn the result back into U for the flux solver
function primitive_to_conserved(W::SVector{5, Float64})
    ρ, v_r, v_z, v_φ, P = W
    
    # CRITICAL FIX: Do not hardcode Gamma!
    # Use the same logic as the EOS to find the correct Gamma for this density.
    if ρ < RHO_NUC
        γ_local = GAMMA_1
    else
        γ_local = GAMMA_2
    end
    
    kinetic = 0.5 * ρ * (v_r^2 + v_z^2 + v_φ^2)
    internal = P / (γ_local - 1.0) # Invert EOS
    E = internal + kinetic
    
    return StateVec(ρ, ρ*v_r, ρ*v_z, ρ*v_φ, E)
end

# 3. THE SLOPE LIMITER (MinMod)
# Prevents oscillations near shocks by picking the smallest slope.
function minmod(a::Float64, b::Float64)
    # If slopes have same sign, take the smaller magnitude.
    # If slopes have opposite signs, it's a peak/trough (shock/extremum) -> Flatten it (return 0).
    if a * b > 0.0 
        return sign(a) * min(abs(a), abs(b))
    else
        return 0.0 
    end
end

# 4. RECONSTRUCTION (PLM)
# Input: The cell center (i) and its neighbors (i-1, i+1)
# Output: Reconstructed states at the LEFT face and RIGHT face of the CENTER cell.
function reconstruct_cell_states(U_minus, U_center, U_plus)
    # Convert all to Primitives for cleaner reconstruction
    W_minus  = get_primitive(U_minus)
    W_center = get_primitive(U_center)
    W_plus   = get_primitive(U_plus)
    
    # Calculate Slopes
    slope_L = W_center - W_minus
    slope_R = W_plus - W_center
    
    # Apply MinMod Limiter to each component
    slope_limited = map(minmod, slope_L, slope_R)
    
    # Reconstruct states at the cell edges
    # Left Face (i - 1/2) = Center - 0.5 * Slope
    W_face_left  = W_center - 0.5 * slope_limited
    
    # Right Face (i + 1/2) = Center + 0.5 * Slope
    W_face_right = W_center + 0.5 * slope_limited
    
    return primitive_to_conserved(W_face_left), primitive_to_conserved(W_face_right)
end

# ==============================================================================
# (PART 2: HLLC FLUX SOLVER)
# ==============================================================================

# 1. HELPER: Calculate Physical Flux F(U)
function get_flux_vector(U::StateVec, direction::Symbol)
    W = get_primitive(U)
    ρ, v_r, v_z, v_φ, P = W
    E = U[5]
    
    if direction == :r # Radial Flux
        v_n = v_r
        return StateVec(
            ρ * v_n,            # Mass Flux
            ρ * v_n * v_r + P,  # Radial Momentum Flux (+Pressure)
            ρ * v_n * v_z,      # Vertical Momentum Flux
            ρ * v_n * v_φ,      # Angular Momentum Flux
            (E + P) * v_n       # Energy Flux
        )
    else # Vertical Flux (z)
        v_n = v_z
        return StateVec(
            ρ * v_n,
            ρ * v_n * v_r,      
            ρ * v_n * v_z + P,  
            ρ * v_n * v_φ,
            (E + P) * v_n
        )
    end
end

# 2. THE MAIN SOLVER (HLLC)
# Calculates the flux across an interface between state U_L and U_R
function flux_hllc(U_L::StateVec, U_R::StateVec, direction::Symbol)
    # A. Get Primitives
    W_L = get_primitive(U_L)
    W_R = get_primitive(U_R)
    
    ρ_L, v_r_L, v_z_L, v_φ_L, P_L = W_L
    ρ_R, v_r_R, v_z_R, v_φ_R, P_R = W_R
    
    # Select normal velocity
    if direction == :r
        v_L, v_R = v_r_L, v_r_R
    else
        v_L, v_R = v_z_L, v_z_R
    end
    
    # B. Calculate Sound Speeds
    gamma_L = (ρ_L < RHO_NUC) ? GAMMA_1 : GAMMA_2
    cs_L = sqrt(gamma_L * P_L / (ρ_L + 1e-20))

    gamma_R = (ρ_R < RHO_NUC) ? GAMMA_1 : GAMMA_2
    cs_R = sqrt(gamma_R * P_R / (ρ_R + 1e-20))
    
    # C. Estimate Wave Speeds (Davis/Einfeldt)
    S_L = min(v_L - cs_L, v_R - cs_R)
    S_R = max(v_L + cs_L, v_R + cs_R)
    
    # D. Handle Supersonic Cases (Optimization)
    if S_L >= 0.0
        return get_flux_vector(U_L, direction)
    elseif S_R <= 0.0
        return get_flux_vector(U_R, direction)
    end
    
    # E. Calculate Intermediate Wave Speed (S_star)
    # HLLC Contact Wave Speed
    denom = ρ_L*(S_L - v_L) - ρ_R*(S_R - v_R)
    # Safety: avoid div by zero if states are identical
    if abs(denom) < 1e-10
        return 0.5 * (get_flux_vector(U_L, direction) + get_flux_vector(U_R, direction))
    end
    
    S_star = (P_R - P_L + ρ_L*v_L*(S_L - v_L) - ρ_R*v_R*(S_R - v_R)) / denom
    
    # F. Calculate Star State Fluxes
    # We are in the intermediate region (S_L < 0 < S_R)
    if S_star >= 0.0
        # Region: S_L <= x/t <= S_star (Left Star State)
        
        # Factor = rho_star_L
        factor = ρ_L * (S_L - v_L) / (S_L - S_star)
        
        # Construct U_star_L
        U_star_L = StateVec(
            factor,                                         # Density*
            factor * (direction == :r ? S_star : v_r_L),    # Mom_r*
            factor * (direction == :z ? S_star : v_z_L),    # Mom_z*
            factor * v_φ_L,                                 # Mom_phi*
            factor * (U_L[5]/ρ_L + (S_star - v_L)*(S_star + P_L/(ρ_L*(S_L-v_L)))) # Energy*
        )
        
        F_L = get_flux_vector(U_L, direction)
        return F_L + S_L * (U_star_L - U_L)
        
    else
        # Region: S_star <= x/t <= S_R (Right Star State)
        
        factor = ρ_R * (S_R - v_R) / (S_R - S_star)
        
        U_star_R = StateVec(
            factor,
            factor * (direction == :r ? S_star : v_r_R),
            factor * (direction == :z ? S_star : v_z_R),
            factor * v_φ_R,
            factor * (U_R[5]/ρ_R + (S_star - v_R)*(S_star + P_R/(ρ_R*(S_R-v_R))))
        )
        
        F_R = get_flux_vector(U_R, direction)
        return F_R + S_R * (U_star_R - U_R)
    end
end
# (PART 3: HLLC FLUX SOLVER)(gudnov equation solver)
function compute_timestep(U, grid)
    dt_min = 1.0e20
    CFL = 0.4
    
    for j in (grid.ng+1):(grid.ng+grid.Nz), i in (grid.ng+1):(grid.ng+grid.Nr)
        u = U[i,j]
        rho = u[1]
        
        # Re-derive primitive vars locally to get sound speed
        v_sq = (u[2]^2 + u[3]^2 + u[4]^2) / (rho^2 + 1e-20)
        v_mag = sqrt(v_sq)
        internal_E = u[5] - 0.5 * rho * v_sq
        
        # ASK THE EOS FOR SOUND SPEED
        _, cs = equation_of_state(rho, max(internal_E, 1e-10))
        
        dt_cell = min(grid.dr, grid.dz) / (v_mag + cs + 1e-20)
        dt_min = min(dt_min, dt_cell)
    end
    return CFL * dt_min
end

function add_geometric_sources!(dU, U, grid)## might be parallelized
    # Iterate over ACTIVE cells only
    for j in (grid.ng+1):(grid.ng+grid.Nz)
        for i in (grid.ng+1):(grid.ng+grid.Nr)
            
            r = grid.r_centers[i]
            
            # Avoid division by zero at the exact center
            if r < 1e-10 
                r = 1e-10 
            end
            
            W = get_primitive(U[i, j])
            ρ, v_r, v_z, v_φ, P = W
            
            # 1. Radial Momentum Source: (P + ρ v_φ^2) / r
            # This "Pressure Source" prevents artificial collapse at r=0
            S_mom_r = (P + ρ * v_φ^2) / r
            
            # 2. Update the change-in-state (dU)
            # dU is accumulative, so we add +=
            current_dU = dU[i, j]
            
            # We only modify the Radial Momentum component (Index 2)
            dU[i, j] = StateVec(
                current_dU[1],
                current_dU[2] + S_mom_r, 
                current_dU[3],
                current_dU[4],
                current_dU[5]
            )
        end
    end
end

# A. Safety Floor Helper (Prevents NaNs during collapse)
function enforce_floors!(U, grid)
    floor_rho = 1e-10
    floor_pre = 1e-10
    
    # Iterate over active domain + ghost cells
    for j in 1:size(U, 2), i in 1:size(U, 1)
        u = U[i, j]
        
        # 1. Check Density
        current_rho = u[1]
        
        # 2. Check Pressure (via Internal Energy)
        # Calculate current internal energy: E_int = E_total - E_kinetic
        inv_rho = 1.0 / (current_rho + 1e-20)
        kinetic = 0.5 * current_rho * ( (u[2]*inv_rho)^2 + (u[3]*inv_rho)^2 + (u[4]*inv_rho)^2 )
        internal_E = u[5] - kinetic
        pressure = (1.3333 - 1.0) * internal_E
        
        # 3. Apply Correction if needed
        if current_rho < floor_rho || pressure < floor_pre
             # Reset to a safe floor state with zero velocity
             # Energy = P / (gamma - 1)
             safe_E = floor_pre / (1.3333 - 1.0)
             U[i, j] = StateVec(max(current_rho, floor_rho), 0.0, 0.0, 0.0, safe_E)
        end
    end
end

function calculate_accretion_rate(U, grid, radius_threshold)
    # 1. Find the radial index closest to our threshold (e.g., 0.1 code units)
    # We look for the cell center that is closest to radius_threshold
    idx_r = 1
    min_diff = 1e9
    for i in (grid.ng+1):(grid.ng+grid.Nr)
        diff = abs(grid.r_centers[i] - radius_threshold)
        if diff < min_diff
            min_diff = diff
            idx_r = i
        end
    end
    
    # 2. Integrate Inward Mass Flux
    m_dot = 0.0
    
    # Iterate vertically (Z) at this fixed Radius
    for j in (grid.ng+1):(grid.ng+grid.Nz)
        u = U[idx_r, j]
        rho = u[1]
        # Radial Velocity (v_r)
        v_r = u[2] / (rho + 1e-20)
        
        # Only count matter falling IN (negative velocity)
        if v_r < 0.0
            # Flux = Density * Velocity * Area
            # Area of the outer face of a cylindrical cell = 2 * pi * r * dz
            area = 2 * π * grid.r_centers[idx_r] * grid.dz
            flux = rho * abs(v_r)
            
            m_dot += flux * area
        end
    end
    
    return m_dot
end

# B. The Main Update Function
function hydro_update!(U_new, U, grid, dt, config::SimConfig) 
    dU = zeros(typeof(U[1,1]), size(U)) 
    Nr, Nz, ng = grid.Nr, grid.Nz, grid.ng

    # --- 0. CORE STATUS (Neutrino Engine) ---
    center_idx_r = ng + 1
    center_idx_z = ng + Nz ÷ 2
    rho_center = U[center_idx_r, center_idx_z][1]
    
    # Turn on Lightbulb if core is dense and config allows it
    L_nu_current = (rho_center > 1500.0 && config.neutrinos_on) ? 5000.0 : 0.0

    # --- 1. FLUX CALCULATION (Radial) ---
    for j in (ng+1):(ng+Nz)
        for i in (ng):(ng+Nr) 
            _, U_L_face = reconstruct_cell_states(U[i-1, j], U[i, j], U[i+1, j])
            U_R_face, _ = reconstruct_cell_states(U[i, j], U[i+1, j], U[i+2, j])
            
            F = flux_hllc(U_L_face, U_R_face, :r)
            
            r_face = grid.r_centers[i] + 0.5 * grid.dr 
            Area = 2 * π * r_face * grid.dz
            
            if r_face > 1e-10
                if i >= (ng+1) 
                    dU[i, j] -= F * (dt * Area / grid.volumes[i, j])
                end
                if (i+1) <= (ng+Nr) 
                    dU[i+1, j] += F * (dt * Area / grid.volumes[i+1, j])
                end
            end
        end
    end

    # --- 2. FLUX CALCULATION (Vertical) ---
    for i in (ng+1):(ng+Nr)
        for j in (ng):(ng+Nz)
            _, U_L_face = reconstruct_cell_states(U[i, j-1], U[i, j], U[i, j+1])
            U_R_face, _ = reconstruct_cell_states(U[i, j], U[i, j+1], U[i, j+2])
            
            F = flux_hllc(U_L_face, U_R_face, :z)
            
            r = grid.r_centers[i]
            r_outer = r + 0.5*grid.dr
            r_inner = max(r - 0.5*grid.dr, 0.0) 
            Area = π * (r_outer^2 - r_inner^2)
            
            if j >= (ng+1)
                dU[i, j] -= F * (dt * Area / grid.volumes[i, j])
            end
            if (j+1) <= (ng+Nz)
                dU[i, j+1] += F * (dt * Area / grid.volumes[i, j+1])
            end
        end
    end

    # --- 3. SOURCE TERMS (Gravity & Geometry) ---
    # Hooking up the new config switchboard!
    g_r, g_z = calculate_gravity(U, grid, config)
    
    for j in (ng+1):(ng+Nz)
        for i in (ng+1):(ng+Nr)
            r = grid.r_centers[i]
            if r < 1e-10; r = 1e-10; end 
            
            u_curr = U[i, j]
            W = get_primitive(u_curr)
            ρ, v_r, v_z, v_φ, P = W
            
            # Geometric squeezing correction
            S_geom = (P + ρ * v_φ^2) / r
            
            # Gravity
            S_grav_r = ρ * g_r[i, j]
            S_grav_z = ρ * g_z[i, j]
            S_grav_E = (S_grav_r * v_r) + (S_grav_z * v_z)
            
            # Neutrinos
            kinetic = 0.5 * ρ * (v_r^2 + v_z^2 + v_φ^2)
            E_int = u_curr[5] - kinetic
            r_sph = sqrt(r^2 + grid.z_centers[j]^2)
            dE_nu = calculate_neutrino_source(ρ, r_sph, E_int, dt, L_nu_current)
            
            current_dU = dU[i, j]
            
            dU[i, j] = StateVec(
                current_dU[1],                       
                current_dU[2] + (S_geom + S_grav_r) * dt, 
                current_dU[3] + S_grav_z * dt,       
                current_dU[4],                       
                current_dU[5] + S_grav_E * dt + dE_nu 
            )
        end
    end

    # --- 4. FINAL UPDATE ---
    for idx in eachindex(U)
        U_new[idx] = U[idx] + dU[idx]
    end
    
    enforce_floors!(U_new, grid)   
    apply_boundary_conditions!(U_new, grid)
end

# 1. COMPUTE TIMESTEP (CFL CONDITION)
function compute_timestep(U, grid)
    dt_min = 1.0e20
    CFL = 0.4 # Courant Factor (Stability: must be < 0.5 for explicit code)
    
    # Iterate over ACTIVE cells only
    for j in (grid.ng+1):(grid.ng+grid.Nz)
        for i in (grid.ng+1):(grid.ng+grid.Nr)
            u = U[i,j]
            rho = u[1]
            
            # Re-derive primitive vars locally to get sound speed
            # Safety: Add epsilon to rho
            v_sq = (u[2]^2 + u[3]^2 + u[4]^2) / (rho^2 + 1e-20)
            v_mag = sqrt(v_sq)
            
            # Internal Energy = Total - Kinetic
            internal_E = u[5] - 0.5 * rho * v_sq
            
            # ASK THE EOS FOR SOUND SPEED
            # Safety: Ensure internal energy is positive
            _, cs = equation_of_state(rho, max(internal_E, 1e-10))
            
            # Characteristic speed = |v| + cs
            wave_speed = v_mag + cs + 1e-20
            
            # Min cell dimension
            d_min = min(grid.dr, grid.dz)
            
            dt_cell = d_min / wave_speed
            dt_min = min(dt_min, dt_cell)
        end
    end
    
    # Global Reduction (if we were using MPI, we'd reduce here)
    return CFL * dt_min
end

# 2. GEOMETRIC SOURCE TERMS (Cylindrical Coordinates)
# In 2D Cylindrical (r,z), the radial momentum equation has a term P/r 
# and the centrifugal term ρ*v_φ^2 / r.
function add_geometric_sources!(dU, U, grid)
    # Iterate over ACTIVE cells only
    for j in (grid.ng+1):(grid.ng+grid.Nz)
        for i in (grid.ng+1):(grid.ng+grid.Nr)
            
            r = grid.r_centers[i]
            
            # Avoid division by zero at the exact center axis
            if r < 1e-10 
                r = 1e-10 
            end
            
            W = get_primitive(U[i, j])
            ρ, v_r, v_z, v_φ, P = W
            
            # Source for Radial Momentum: (P + ρ v_φ^2) / r
            # Note: P/r comes from the geometric expansion of the divergence operator in cylindrical coords.
            S_mom_r = (P + ρ * v_φ^2) / r
            
            # Update the change-in-state (dU) - ONLY Radial Momentum changes
            current_dU = dU[i, j]
            dU[i, j] = StateVec(
                current_dU[1],
                current_dU[2] + S_mom_r, 
                current_dU[3],
                current_dU[4],
                current_dU[5]
            )
        end
    end
end

# 3. SAFETY FLOOR (Prevents unphysical states)
function enforce_floors!(U, grid)
    floor_rho = 1e-10
    floor_pre = 1e-10
    
    # Iterate over active domain + ghost cells
    for j in 1:size(U, 2), i in 1:size(U, 1)
        u = U[i, j]
        
        current_rho = u[1]
        
        # Calculate Pressure
        inv_rho = 1.0 / (current_rho + 1e-20)
        v_sq = (u[2]*inv_rho)^2 + (u[3]*inv_rho)^2 + (u[4]*inv_rho)^2 
        internal_E = u[5] - 0.5 * current_rho * v_sq
        
        # Simple Gamma check for floor logic
        gamma_local = (current_rho < RHO_NUC) ? GAMMA_1 : GAMMA_2
        pressure = (gamma_local - 1.0) * internal_E
        
        # Reset if unphysical
        if current_rho < floor_rho || pressure < floor_pre
             # Reset to vacuum floor with zero velocity
             safe_E = floor_pre / (gamma_local - 1.0)
             U[i, j] = StateVec(max(current_rho, floor_rho), 0.0, 0.0, 0.0, safe_E)
        end
    end
end

# ==============================================================================
# --PHASE 4: PHYSICS MODULES--
# ==============================================================================

# PART 1: GRAVITY 
#Paczyński–Wiita potential for pseudo gr approach. skimmed through this paper for it https://www.aanda.org/articles/aa/pdf/2009/22/aa12155-09.pdf
# $\nabla^2 \Phi = 4\pi G \rho$
#Used a Successive Over-Relaxation (SOR) solver - Numerical Recipes chapter 17. This paper shows why the monopole expansion breaks down https://iopscience.iop.org/article/10.1088/0004-637X/778/2/181
#SOR is used for gravity in the NUMERICAL METHODS IN ASTROPHYSICS An Introduction by Peter Bodenheimer, Grecory P. LaugHun, Michat RozvczkA, Harowo W. YoRKE  book
function calculate_gravity(U, grid, config::SimConfig)
    # 1. NO GRAVITY
    if config.gravity_model == :none
        return zeros(size(U)), zeros(size(U))
    end
    
    # --- Shared 1D Mass Integration (Used by Monopole & Pseudo-GR) ---
    Nr, Nz, ng = grid.Nr, grid.Nz, grid.ng
    R_max_diag = sqrt(grid.r_centers[end]^2 + grid.z_centers[end]^2)
    dr_shell = grid.dr 
    N_shells = ceil(Int, R_max_diag / dr_shell) + 5
    mass_shells = zeros(N_shells)
    
    if config.gravity_model in (:monopole, :pseudo_gr)
        for j in (ng+1):(ng+Nz), i in (ng+1):(ng+Nr)
            r, z = grid.r_centers[i], grid.z_centers[j]
            r_sph = sqrt(r^2 + z^2)
            idx = floor(Int, r_sph / dr_shell) + 1
            if idx <= N_shells
                mass_shells[idx] += U[i, j][1] * grid.volumes[i, j]
            end
        end
    end
    M_enclosed = cumsum(mass_shells)

    g_r, g_z = zeros(size(U)), zeros(size(U))

    # 2. NEWTONIAN MONOPOLE
    if config.gravity_model == :monopole
        for j in (ng+1):(ng+Nz), i in (ng+1):(ng+Nr)
            r, z = grid.r_centers[i], grid.z_centers[j]
            r_sph = sqrt(r^2 + z^2)
            if r_sph > 1e-10
                idx = min(floor(Int, r_sph / dr_shell) + 1, N_shells)
                g_mag = -1.0 * M_enclosed[idx] / (r_sph^2)
                g_r[i, j] = g_mag * (r / r_sph)
                g_z[i, j] = g_mag * (z / r_sph)
            end
        end
        return g_r, g_z
    end

    # 3. PSEUDO-GR (Paczynski-Wiita)
    if config.gravity_model == :pseudo_gr
        c_light = 26.02 # Code units
        for j in (ng+1):(ng+Nz), i in (ng+1):(ng+Nr)
            r, z = grid.r_centers[i], grid.z_centers[j]
            r_sph = sqrt(r^2 + z^2)
            if r_sph > 1e-10
                idx = min(floor(Int, r_sph / dr_shell) + 1, N_shells)
                M = M_enclosed[idx]
                R_s = 2.0 * M / (c_light^2)
                effective_r = max(r_sph - R_s, 1e-5)
                g_mag = -1.0 * M / (effective_r^2)
                g_r[i, j] = g_mag * (r / r_sph)
                g_z[i, j] = g_mag * (z / r_sph)
            end
        end
        return g_r, g_z
    end

    # 4. 2D POISSON SOLVER (Elliptical SOR)
    if config.gravity_model == :poisson_2d
        Phi = zeros(size(U))
        dr2, dz2 = grid.dr^2, grid.dz^2
        omega = 1.7 # Over-relaxation
        
        # Iterative solver for ∇²Φ = 4πGρ
        for iter in 1:150
            for j in (ng+1):(ng+Nz), i in (ng+1):(ng+Nr)
                r, rho = grid.r_centers[i], U[i, j][1]
                
                Phi_right = (i == ng+Nr) ? 0.0 : Phi[i+1, j]
                Phi_left  = (i == ng+1)  ? Phi[i+1, j] : Phi[i-1, j]
                Phi_top   = (j == ng+Nz) ? 0.0 : Phi[i, j+1]
                Phi_bot   = (j == ng+1)  ? 0.0 : Phi[i, j-1]
                
                Phi_new = (dr2 * dz2) / (2*(dr2 + dz2)) * (
                    (Phi_right + Phi_left)/dr2 + 
                    (1.0/r)*(Phi_right - Phi_left)/(2*grid.dr) + 
                    (Phi_top + Phi_bot)/dz2 - 
                    4 * π * 1.0 * rho
                )
                Phi[i, j] = (1.0 - omega) * Phi[i, j] + omega * Phi_new
            end
        end
        
        # Vector Calculus: g = -∇Φ
        for j in (ng+1):(ng+Nz), i in (ng+1):(ng+Nr)
            Phi_right = (i == ng+Nr) ? 0.0 : Phi[i+1, j]
            Phi_left  = (i == ng+1)  ? Phi[i+1, j] : Phi[i-1, j]
            Phi_top   = (j == ng+Nz) ? 0.0 : Phi[i, j+1]
            Phi_bot   = (j == ng+1)  ? 0.0 : Phi[i, j-1]
            
            g_r[i, j] = -(Phi_right - Phi_left) / (2 * grid.dr)
            g_z[i, j] = -(Phi_top - Phi_bot) / (2 * grid.dz)
        end
        return g_r, g_z
    end
end

# PART 2: NEUTRINO PHYSICS (The "Lightbulb")
function calculate_neutrino_source(rho, r_sph, internal_E, dt, L_nu)
    # Cooling: Approximate cooling function (Bremsstrahlung-like)
    # Rate ~ rho^1.5 * T (simplified here)
    cooling_rate = 0.05 * rho^1.5 
    
    # Heating: "Lightbulb" approximation
    heating_rate = 0.0
    
    # Heating only works in the "Gain Region" (outside the dense core)
    # r_sph > 0.15 (code units) ~ 150 km
    if r_sph > 0.15 && L_nu > 0.0
        # Flux drops as 1/r^2
        dist = max(r_sph, 0.05)
        flux = L_nu / (dist^2)
        
        # Opacity: Interaction probability scales with density
        opacity = rho * 0.1
        
        heating_rate = flux * opacity
    end
    
    # Net change in Energy Density
    dQ = (heating_rate - cooling_rate) * dt
    
    # Safety: Don't cool below zero
    max_cool = 0.5 * internal_E # Don't remove more than 50% of energy in one step
    if dQ < -max_cool
        dQ = -max_cool
    end

    return dQ
end



# ==============================================================================
# --PHASE 5: DIAGNOSTICS & VISUALIZATION--
# ==============================================================================

function calculate_diagnostics(U, grid, t)
    # 1. Setup Accumulators
    total_mass = 0.0
    total_energy = 0.0
    shock_radius = 0.0
    max_density_grad = 0.0
    pns_mass = 0.0
    
    # Mid-plane index for shock detection
    mid_z = grid.ng + grid.Nz ÷ 2
    
    # 2. Loop over grid
    for i in (grid.ng+1):(grid.ng+grid.Nr)
        # Get geometry
        r = grid.r_centers[i]
        vol_col = 0.0
        
        # A. Shock Finding (1D Slice at Equator)
        # Look for steepest negative density gradient
        rho_curr = U[i, mid_z][1]
        rho_next = U[i+1, mid_z][1]
        
        # Simple gradient magnitude
        grad = abs(rho_next - rho_curr) 
        if grad > max_density_grad && r > 0.0
            max_density_grad = grad
            shock_radius = r
        end
        
        # B. Global Sums (2D Integration)
        for j in (grid.ng+1):(grid.ng+grid.Nz)
            u = U[i,j]
            vol = grid.volumes[i,j]
            
            # Mass
            total_mass += u[1] * vol
            
            # PNS Mass (Proto-Neutron Star)
            # Definition: Density > 10^10 g/cm^3 (approx 1000 code units)
            if u[1] > 1000.0
                pns_mass += u[1] * vol
            end
            
            # Total Energy (Internal + Kinetic)
            # Note: This ignores Gravitational Potential Energy, so it won't be strictly conserved
            # as gravity does work on the gas.
            total_energy += u[5] * vol
        end
    end
    
    return (
        time = t,
        mass = total_mass,
        energy = total_energy,
        shock_r = shock_radius,
        pns_m = pns_mass
    )
end

function plot_supernova(U, grid, step_count, time)
    # 1. EXTRACT DATA (Active Grid Only)
    # We create a matrix of size (Nr, Nz)
    density_map = zeros(grid.Nr, grid.Nz)
    
    # Fill the map
    for i in 1:grid.Nr
        for j in 1:grid.Nz
            # Map Active Index 1 -> Internal Index ng+1
            rho = U[grid.ng+i, grid.ng+j][1]
            
            # Log scale is crucial for Supernovae
            # Clamp low values to -10 to avoid log(0) errors
            val = rho > 1e-10 ? rho : 1e-10
            density_map[i,j] = log10(val) 
        end
    end
    
    # 2. EXTRACT AXES
    # Extract only the active cell centers
    rs = grid.r_centers[grid.ng+1 : grid.ng+grid.Nr]
    zs = grid.z_centers[grid.ng+1 : grid.ng+grid.Nz]
    
    # 3. GENERATE PLOT
    # heatmap(x, y, z) -> x=columns(z), y=rows(r)
    # clims: (-6, 1.5) covers range from Vacuum (1e-6) to Core (10)
    p = heatmap(zs, rs, density_map, 
        title="Density (Log10) | t=$(round(time, digits=4))",
        xlabel="Z [code units]",
        ylabel="R [code units]",
        color=:magma,
        aspect_ratio=:equal,
        clims=(-5, 1.5), 
        size=(600, 300)
    )
    
    # 4. SAVE
    filename = "supernova_step_$(lpad(step_count, 4, '0')).png" 
    savefig(p, filename)
    println(">> Plot saved: $filename")
end
function verify_gravity_smoothness(U, grid)
    # Calculate gravity using your existing function
    g_r, g_z = calculate_gravity(U, grid)
    
    # Extract the profile along the diagonal (where staircase errors are worst)
    diag_indices = [ (i, i) for i in 1:min(grid.Nr, grid.Nz) ]
    
    rs = Float64[]
    gs = Float64[]
    
    for (i, j) in diag_indices
        # ACTIVE cells only (offset by ng)
        ii = i + grid.ng
        jj = j + grid.ng
        
        r = grid.r_centers[ii]
        z = grid.z_centers[jj]
        dist = sqrt(r^2 + z^2)
        
        # Magnitude of gravity vector
        g_mag = sqrt(g_r[ii, jj]^2 + g_z[ii, jj]^2)
        
        push!(rs, dist)
        push!(gs, g_mag)
    end
    
    # Plot
    p = plot(rs, gs, 
        title="Gravity Profile (Diagonal)", 
        xlabel="Distance R [code units]", 
        ylabel="|g| (Acceleration)",
        marker=:circle,
        label="Computed Gravity"
    )
    
    # Theoretical Curve (Newtonian Point Mass approximation for outside core)
    # g ~ 1/r^2
    # We match the scale to the last point
    if length(rs) > 0
        C = gs[end] * rs[end]^2
        theory = [C / r^2 for r in rs]
        plot!(p, rs, theory, label="Theory (1/r^2)", linestyle=:dash)
    end
    
    display(p)
end

# -- SAFETY CHECKS --
function run_safety_checks(U, grid, t)
    is_healthy = true
    
    # Check a few random points to save time, or check all?
    # Checking all is safer for debugging.
    for idx in eachindex(U)
        u = U[idx]
        
        # 1. Positivity
        if u[1] < 0.0 || isnan(u[1])
            println("!!! CRITICAL FAILURE: Negative/NaN Density at index $idx")
            return false
        end
        
        # 2. Energy
        if u[5] < 0.0 || isnan(u[5])
            println("!!! CRITICAL FAILURE: Negative/NaN Energy at index $idx")
            return false
        end
        
        # 3. Speed Limit (Stability Check)
        rho = u[1]
        v_mag = sqrt(u[2]^2 + u[3]^2 + u[4]^2) / (rho + 1e-20)
        
        # If velocity exceeds ~50,000 km/s (approx 20.0 code units)
        if v_mag > 20.0 
            println("!!! WARNING: Superluminal Velocity ($v_mag) detected at t=$t")
            # We don't crash, but we warn
        end
    end
    
    return true
end

function run_four_panel_experiment()
    println("\n[ INITIALIZING 4-PANEL MULTIVERSE RUN ]")
    
    # 1. Setup the 4 Configurations
    models = [:none, :monopole, :pseudo_gr, :poisson_2d]
    titles = ["1. No Gravity", "2. Newtonian Monopole", "3. Pseudo-GR", "4. 2D Poisson"]
    
    # Configuration setup (Using config[1] to control global rendering options)
    configs = [SimConfig(
        "Model_$m", :supernova, m,
        80, 160, 2.0, 4.0, 0.45,  
        false, 30, 5,              # render_video=true, 30 FPS, plot every 5 steps
        true, true, 0.05, 0.8     
    ) for m in models]
    
    # --- A. SETUP OUTPUT FOLDER & CSVs ---
    timestamp = Dates.format(now(), "yyyy-mm-dd_HH-MM")
    output_dir = joinpath("Simulation_Results", "4Panel_Multiverse_$timestamp")
    mkpath(output_dir)
    
    csv_paths = String[]
    for c in configs
        path = joinpath(output_dir, "physics_log_$(c.name).csv")
        push!(csv_paths, path)
        open(path, "w") do io
            println(io, "Step,Time,dt,Shock_Radius,Max_Mach,Core_Density,Total_Mass,Total_Kinetic_E,Total_Internal_E")
        end
    end

    # --- B. ALLOCATE GRIDS & STATES ---
    grids = [create_grid(c.Nr, c.Nz, c.R_max, c.Z_max) for c in configs]
    Us = [setup_experiment_state(grids[i], configs[i]) for i in 1:4]
    for i in 1:4; apply_boundary_conditions!(Us[i], grids[i]); end
    
    U_stars = deepcopy(Us)
    U_news  = deepcopy(Us)
    
    # --- C. MAKIE 2x2 SETUP ---
    fig = CairoMakie.Figure(size = (1200, 800), backgroundcolor = :black)
    observables = [CairoMakie.Observable(zeros(grids[i].Nz, grids[i].Nr)) for i in 1:4]
    
    for i in 1:4
        row = (i-1) ÷ 2 + 1
        col = (i-1) % 2 + 1
        
        ax = CairoMakie.Axis(fig[row, col], 
            title = titles[i], titlecolor = :white,
            aspect = CairoMakie.DataAspect(), backgroundcolor = :black,
            xticklabelcolor = :white, yticklabelcolor = :white
        )
        
        hm = CairoMakie.heatmap!(ax, 
            grids[i].z_centers[grids[i].ng+1:end], 
            grids[i].r_centers[grids[i].ng+1:end], 
            observables[i], 
            colormap = :magma, colorrange = (-5, 3) 
        )
        if col == 2 
            CairoMakie.Colorbar(fig[row, 3], hm, labelcolor=:white, ticklabelcolor=:white)
        end
    end

    # --- D. THE SYNCHRONIZED TIME LOOP ---
    # Wrapped in a function so we can pass it to CairoMakie.record or run it standalone
    function run_time_loop(record_io = nothing)
        t = 0.0
        step = 0
        next_plot_step = 0
        
        while t < configs[1].t_end
            # Synchronize time step across all 4 universes
            dt = minimum([compute_timestep(Us[i], grids[i]) for i in 1:4])
            if t + dt > configs[1].t_end; dt = configs[1].t_end - t; end
            
            # Step all 4 forward
            for i in 1:4
                hydro_update!(U_stars[i], Us[i], grids[i], dt, configs[i])
                hydro_update!(U_news[i], U_stars[i], grids[i], dt, configs[i])
                for j in eachindex(Us[i]); U_news[i][j] = 0.75*Us[i][j] + 0.25*U_news[i][j]; end
                hydro_update!(U_stars[i], U_news[i], grids[i], dt, configs[i])
                for j in eachindex(Us[i]); Us[i][j] = (1.0/3.0)*Us[i][j] + (2.0/3.0)*U_stars[i][j]; end
            end
            
            t += dt
            step += 1
            
            # Diagnostics & Plotting Update
            if step >= next_plot_step
                @printf("\rStep %d | Synchronized T=%.4f", step, t)
                
                for i in 1:4
                    # 1. Calculate Diagnostics & Save to CSV
                    diag = calculate_rich_diagnostics(Us[i], grids[i], t)
                    open(csv_paths[i], "a") do io
                        println(io, "$step,$t,$dt,$(diag.shock_r),$(diag.max_mach),$(diag.max_rho),$(diag.mass),$(diag.ke),$(diag.ie)")
                    end
                    
                    # 2. Update Visuals
                    dens_data = [log10(max(Us[i][grids[i].ng+r, grids[i].ng+z][1], 1e-10)) 
                                 for z in 1:grids[i].Nz, r in 1:grids[i].Nr]
                    observables[i][] = dens_data
                end
                
                # 3. Handle Output (Video vs Frames)
                if configs[1].render_video && record_io !== nothing
                    CairoMakie.recordframe!(record_io)
                elseif !configs[1].render_video
                    filename = joinpath(output_dir, "frame_$(lpad(step, 5, '0')).png")
                    CairoMakie.save(filename, fig)
                end
                
                next_plot_step += configs[1].plot_every_n_steps
            end
        end
    end

    # --- E. EXECUTE BASED ON CONFIG ---
    if configs[1].render_video
        video_filename = joinpath(output_dir, "gravity_comparison.mp4")
        println("\n>> Recording 4-Panel Video to: $video_filename")
        CairoMakie.record(fig, video_filename; framerate = configs[1].video_fps) do io
            run_time_loop(io)
        end
    else
        println("\n>> Rendering Individual Frames to: $output_dir")
        run_time_loop(nothing)
    end
    
    println("\n[ MULTIVERSE EXPERIMENT COMPLETE ]")
end
# ==============================================================================
# --PHASE 6: MAIN SIMULATION DRIVER--
# ==============================================================================

# 1. CONFIGURATION STRUCT
struct SimConfig
    name::String
    case::Symbol
    gravity_model::Symbol #:none, :monopole, :pseudo_gr, :poisson_2d
    
    Nr::Int
    Nz::Int
    R_max::Float64
    Z_max::Float64
    t_end::Float64

    render_video::Bool
    video_fps::Int
    plot_every_n_steps::Int 
    
    gravity_on::Bool
    neutrinos_on::Bool
    
    perturbation::Float64
    rotation::Float64
end

# 2. RICH DIAGNOSTICS CALCULATOR
function calculate_rich_diagnostics(U, grid, t)
    # Accumulators
    total_mass = 0.0
    total_kinetic = 0.0
    total_internal = 0.0
    max_density = 0.0
    max_mach = 0.0
    shock_radius = 0.0
    max_grad = 0.0
    
    # Mid-plane for shock detection
    mid_z = grid.ng + grid.Nz ÷ 2
    
    for i in (grid.ng+1):(grid.ng+grid.Nr)
        # 1. Shock Finder (1D Slice)
        rho_curr = U[i, mid_z][1]
        rho_next = U[i+1, mid_z][1]
        grad = abs(rho_next - rho_curr)
        if grad > max_grad && grid.r_centers[i] > 0.1 # Ignore core noise
            max_grad = grad
            shock_radius = grid.r_centers[i]
        end
        
        # 2. Global Integration
        for j in (grid.ng+1):(grid.ng+grid.Nz)
            u = U[i, j]
            vol = grid.volumes[i, j]
            
            rho = u[1]
            if rho > max_density; max_density = rho; end
            
            # Reconstruct Primitive for Mach Number
            inv_rho = 1.0 / (rho + 1e-20)
            vx = u[2] * inv_rho
            vy = u[3] * inv_rho
            vz = u[4] * inv_rho
            v_sq = vx^2 + vy^2 + vz^2
            v_mag = sqrt(v_sq)
            
            kin_E_dens = 0.5 * rho * v_sq
            int_E_dens = u[5] - kin_E_dens
            
            # Sound Speed (Approximate Gamma based on density)
            gamma_local = (rho < 2000.0) ? 1.3333 : 2.5
            P = (gamma_local - 1.0) * int_E_dens
            cs = sqrt(gamma_local * max(P, 1e-10) / (rho + 1e-20))
            
            mach = v_mag / (cs + 1e-20)
            if mach > max_mach; max_mach = mach; end
            
            total_mass += rho * vol
            total_kinetic += kin_E_dens * vol
            total_internal += int_E_dens * vol
        end
    end
    
    return (
        time = t,
        mass = total_mass,
        ke = total_kinetic,
        ie = total_internal,
        max_rho = max_density,
        max_mach = max_mach,
        shock_r = shock_radius
    )
end

# 3. UPDATED PLOTTING WITH PHYSICS HUD
function plot_supernova_hud(U, grid, step, diag, folder::String)
    # Extract Density Map
    density_map = zeros(grid.Nr, grid.Nz)
    for i in 1:grid.Nr, j in 1:grid.Nz
        rho = U[grid.ng+i, grid.ng+j][1]
        val = rho > 1e-10 ? rho : 1e-10
        density_map[i,j] = log10(val)
    end
    
    rs = grid.r_centers[grid.ng+1 : grid.ng+grid.Nr]
    zs = grid.z_centers[grid.ng+1 : grid.ng+grid.Nz]
    
    # Create The "HUD" Title String
    # Formatting: Time, Shock R, Max Mach, Core Density
    hud_title = @sprintf("T=%.3fs | Shock R=%.2f | Mach=%.1f | Core ρ=%.1e", 
                         diag.time, diag.shock_r, diag.max_mach, diag.max_rho)
    
    p = heatmap(zs, rs, density_map, 
        title=hud_title,
        xlabel="Z [Code Units]", ylabel="R [Code Units]",
        color=:magma, aspect_ratio=:equal,
        clims=(-5, 1.5), size=(700, 350),
        right_margin=15Plots.mm
    )
    
    # Save
    filename = joinpath(folder, "frame_$(lpad(step, 5, '0')).png")
    savefig(p, filename)
    print(".") # Progress dot
end

# 4. INITIALIZATION (Standard)
function setup_experiment_state(grid::HydroGrid, config::SimConfig)
    Nr_tot, Nz_tot = length(grid.r_centers), length(grid.z_centers)
    U = Matrix{StateVec}(undef, Nr_tot, Nz_tot)
    
    if config.case == :sedov
        ρ_amb, P_amb, E_blast, R_blast = 1.0, 1e-5, 100.0, 0.1
        for j in 1:Nz_tot, i in 1:Nr_tot
            dist = sqrt(grid.r_centers[i]^2 + grid.z_centers[j]^2)
            P = (dist < R_blast) ? E_blast/((4/3)π*R_blast^3) : P_amb
            U[i, j] = primitive_to_conserved(SVector(ρ_amb, 0.0, 0.0, 0.0, P))
        end
    else # Supernova
        ρ_c, scale, K = 10.0, 0.5, 0.4
        for j in 1:Nz_tot, i in 1:Nr_tot
            r, z = grid.r_centers[i], grid.z_centers[j]
            dist = sqrt(r^2 + z^2)
            ρ = ρ_c / (1 + (dist/scale)^2)^1.5 + 1e-6
            P = K * ρ^1.3333
            
            # Physics: Rotation & Noise
            v_φ = config.rotation * r * exp(-dist/2.0)
            rand_kick = config.perturbation * (rand() - 0.5)
            v_r, v_z = rand_kick, rand_kick
            
            ε = P / (1.3333 - 1.0)
            KE = 0.5 * ρ * (v_r^2 + v_z^2 + v_φ^2)
            U[i, j] = StateVec(ρ, ρ*v_r, ρ*v_z, ρ*v_φ, ε + KE)
        end
    end
    return U
end

# 5. MAIN EXPERIMENT RUNNER
function run_physics_experiment(config::SimConfig)
    # --- A. SETUP OUTPUT ---
    timestamp = Dates.format(now(), "yyyy-mm-dd_HH-MM")
    output_dir = joinpath("Simulation_Results", "$(config.name)_$timestamp")
    mkpath(output_dir)
    
    println("\n[ EXPERIMENT STARTED: $(config.name) ]")
    
    csv_path = joinpath(output_dir, "physics_log.csv")
    open(csv_path, "w") do io
        println(io, "Step,Time,dt,Shock_Radius,Max_Mach,Core_Density,Total_Mass,Total_Kinetic_E,Total_Internal_E")
    end

    # --- B. PHYSICS INIT ---
    grid = create_grid(config.Nr, config.Nz, config.R_max, config.Z_max)
    U = setup_experiment_state(grid, config)
    apply_boundary_conditions!(U, grid)
    
    U_star = deepcopy(U)
    U_new  = deepcopy(U)
    
    # --- C. MAKIE VISUALIZATION SETUP ---
    # FIX: Initialize with (Nz, Nr) to match (X-axis, Y-axis)
    obs_density = CairoMakie.Observable(zeros(grid.Nz, grid.Nr))
    obs_title   = CairoMakie.Observable("Initializing...")
    
    fig = CairoMakie.Figure(size = (800, 400), backgroundcolor = :black)
    
    ax = CairoMakie.Axis(fig[1, 1], 
        xlabel = "Z (Rotation Axis) [1000 km]", 
        ylabel = "R (Radius) [1000 km]",
        aspect = CairoMakie.DataAspect(), backgroundcolor = :black,
        xgridcolor = :gray20, ygridcolor = :gray20,
        title = obs_title, titlecolor = :white,
        xticklabelcolor = :white, yticklabelcolor = :white,
        xlabelcolor = :white, ylabelcolor = :white
    )
    
    # Heatmap: X=Zs, Y=Rs
    hm = CairoMakie.heatmap!(ax, 
        grid.z_centers[grid.ng+1:end], # X Axis vector
        grid.r_centers[grid.ng+1:end], # Y Axis vector
        obs_density,                   # Matrix must be (Nz, Nr)
        colormap = :magma, colorrange = (-5, 3) 
    )
    CairoMakie.Colorbar(fig[1, 2], hm, label = "log10(Density)", labelcolor=:white, ticklabelcolor=:white)

    # --- D. THE LOOP ---
    function run_time_loop(record_io = nothing)
        t = 0.0
        step = 0
        next_plot_step = 0
        
        while t < config.t_end
            dt = compute_timestep(U, grid)
            if t + dt > config.t_end; dt = config.t_end - t; end
            
            # RK3 Integration
            hydro_update!(U_star, U, grid, dt)
            hydro_update!(U_new, U_star, grid, dt)
            for i in eachindex(U); U_new[i] = 0.75*U[i] + 0.25*U_new[i]; end
            hydro_update!(U_star, U_new, grid, dt)
            for i in eachindex(U); U[i] = (1.0/3.0)*U[i] + (2.0/3.0)*U_star[i]; end
            
            t += dt
            step += 1
            
            if step >= next_plot_step
                diag = calculate_rich_diagnostics(U, grid, t)
                
                @printf("\rStep %d | T=%.3f | Mach=%.1f | Shock=%.2f", step, t, diag.max_mach, diag.shock_r)
                
                open(csv_path, "a") do io
                    println(io, "$step,$t,$dt,$(diag.shock_r),$(diag.max_mach),$(diag.max_rho),$(diag.mass),$(diag.ke),$(diag.ie)")
                end
                
                # UPDATE PLOT
                # We iterate j (Z) then i (R) to create the transpose matrix (Nz, Nr)
                # This aligns the data with the axes defined above.
                dens_data = [log10(max(U[grid.ng+i, grid.ng+j][1], 1e-10)) 
                             for j in 1:grid.Nz, i in 1:grid.Nr] # <--- Note: j then i
                
                obs_density[] = dens_data
                obs_title[] = @sprintf("T=%.3fs | Max Mach=%.1f | Core ρ=%.1e", t, diag.max_mach, diag.max_rho)
                
                if config.render_video && record_io !== nothing
                    CairoMakie.recordframe!(record_io)
                elseif !config.render_video
                    filename = joinpath(output_dir, "step_$(lpad(step, 5, '0')).png")
                    CairoMakie.save(filename, fig)
                end
                
                next_plot_step += config.plot_every_n_steps
            end
        end
    end

    if config.render_video
        video_filename = joinpath(output_dir, "simulation_movie.mp4")
        println("\n>> Recording Video to: $video_filename")
        CairoMakie.record(fig, video_filename; framerate = config.video_fps) do io
            run_time_loop(io)
        end
    else
        println("\n>> Rendering Individual Frames")
        run_time_loop(nothing)
    end
    
    println("\n[ EXPERIMENT COMPLETE ]")
end

# ==============================================================================
# 6. RUN CONFIGURATION
# ==============================================================================


run_four_panel_experiment()