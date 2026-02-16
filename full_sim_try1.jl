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

# 1. DEPENDENCIES
using StaticArrays #for vector math
using LinearAlgebra
using Printf
using Plots

# --Phase 1--
# 2. PHYSICAL CONSTANTS (In CGS)
const G_cgs       = 6.674e-8 # gravitational constant
const M_sun_cgs   = 1.989e33 # solar mass
const R_core_cgs  = 1.0e8     # iron core radius - 1000 km

# 3. CODE UNITS (Normalization)
# set G_code = 1.0, M_code = 1.0 (for M_sun), R_code = 1.0 (for 1000km)
const UNIT_DENSITY = M_sun_cgs / (R_core_cgs^3)
const UNIT_VELOCITY = sqrt(G_cgs * M_sun_cgs / R_core_cgs)
const UNIT_TIME    = R_core_cgs / UNIT_VELOCITY
const UNIT_ENERGY  = UNIT_DENSITY * UNIT_VELOCITY^2 ##check if half should be involved

println("Unit Velocity: $(UNIT_VELOCITY/1e5) km/s")
println("Unit Time:     $(UNIT_TIME) s")

# The State Vector U = [ρ, ρv_r, ρv_z, ρv_φ, E]
const StateVec = SVector{5, Float64}

struct HydroGrid
    Nr::Int         # Number of ACTIVE radial cells
    Nz::Int         # Number of ACTIVE vertical cells
    ng::Int         # Number of Ghost cells (we will use 2 as need second order calculations)
    
    dr::Float64     # Radial spacing
    dz::Float64     # Vertical spacing
    
    r_centers::Vector{Float64} # Coordinate of cell centers
    z_centers::Vector{Float64}
    
    # Pre-calculated cell volumes (Cylindrical: V = 2πr * dr * dz)
    volumes::Matrix{Float64}
end

function create_grid(Nr, Nz, R_max, Z_max)
    ng = 2 # Two ghost cells for 2nd order reconstruction so that we can calculate velocity and density at the edges of our grid
    
    # Physical grid spacing
    dr = R_max / Nr
    dz = Z_max / Nz
    
    # Total array size includes ghost cells
    Nr_total = Nr + 2*ng
    Nz_total = Nz + 2*ng
    
    # 1. Generate Radial Centers
    # Physical domain starts at index (ng+1).
    # i=ng+1 corresponds to r = dr/2 (First physical cell)
    # i=1 (Ghost) corresponds to r = -1.5*dr
    r_centers = [ (i - ng - 0.5) * dr for i in 1:Nr_total ]
    
    # 2. Generate Vertical Centers
    # Center z=0 is at the middle of the grid
    z_centers = [ (j - ng - 0.5) * dz - Z_max/2 for j in 1:Nz_total ]
    
    # 3. Pre-compute Volumes
    # dV = 2 * pi * r * dr * dz
    volumes = zeros(Nr_total, Nz_total)
    for j in 1:Nz_total, i in 1:Nr_total
        r_abs = abs(r_centers[i])
        volumes[i, j] = 2 * π * r_abs * dr * dz
    end
    
    return HydroGrid(Nr, Nz, ng, dr, dz, r_centers, z_centers, volumes)
end

function initialize_simulation(grid::HydroGrid)
    Nr_tot = length(grid.r_centers)
    Nz_tot = length(grid.z_centers)
    
    # Create the main data array
    U = Matrix{StateVec}(undef, Nr_tot, Nz_tot)
    
    # Physics Parameters for the Star
    ρ_central = 10.0   # Code units (10 * 2e33/R^3)
    scale_length = 0.5 # Code units (half the core radius)
    γ = 1.3333         # Relativistic gas
    K = 0.1            # Polytropic Constant (Control pressure)
    
    for j in 1:Nz_tot
        for i in 1:Nr_tot
            r = grid.r_centers[i]
            z = grid.z_centers[j]
            
            # Distance from origin
            dist = sqrt(r^2 + z^2)
            
            # 1. Density Profile (Approximation of Lane-Emden)
            # add a "floor" (1e-10) so we never have vacuum 
            ρ = ρ_central / (1 + (dist/scale_length)^2)^1.5 + 1e-6
            
            # 2. Pressure (Polytropic EOS)
            P = K * ρ^γ
            
            # 3. Velocities (Static start)
            v_r = 0.0
            v_z = 0.0
            v_φ = 0.0 # can add rotation later: v_φ = 0.1 * r
            
            # 4. Total Energy Density
            # E = Internal + Kinetic
            # Internal Energy per volume (ε) = P / (γ - 1)
            ε = P / (γ - 1.0)
            KE = 0.5 * ρ * (v_r^2 + v_z^2 + v_φ^2)
            E_total = ε + KE
            
            # 5. Pack into State Vector
            # U = [ρ, ρv_r, ρv_z, ρv_φ, E]
            U[i, j] = StateVec(ρ, ρ*v_r, ρ*v_z, ρ*v_φ, E_total)
        end
    end
    
    return U
end

# --Phase 2--
function apply_boundary_conditions!(U, grid)
    # 1. Setup Indices
    # The "Active" grid (excluding ghost cells) starts at ng+1 and ends at ng+Nr
    Nr, Nz = grid.Nr, grid.Nz
    ng = grid.ng
    
    i_start = ng + 1        # First active radial cell
    i_end   = ng + Nr       # Last active radial cell
    
    j_start = ng + 1        # First active vertical cell
    j_end   = ng + Nz       # Last active vertical cell

    # left boundary is reflective as we are simulating a 2d slice of the 3d cylinder and to the left is the centre of the star, right, up, down is the continuation of the star
    # We iterate over every vertical row (j)
    for j in 1:size(U, 2)
        for g in 1:ng
            # The active cell we are mirroring (counting forward from start)
            active_idx = i_start + (g - 1)
            # The ghost cell we are filling (counting backward from start)
            ghost_idx  = i_start - g
            
            U_active = U[active_idx, j]
            
            # Create the Mirror State
            # U = [ρ, ρvr, ρvz, ρvφ, E]
            U[ghost_idx, j] = StateVec(
                U_active[1],      # Density matches
                -U_active[2],     # FLIP Radial Momentum!
                U_active[3],      # Vertical Momentum matches
                U_active[4],      # Angular Momentum matches
                U_active[5]       # Energy matches
            )
        end
    end

    #RIGHT BOUNDARY (r = R_max): OUTFLOW
    for j in 1:size(U, 2)
        for g in 1:ng
            # Just copy the last active cell into the ghost zones
            # This creates a zero-gradient (flat) boundary
            U[i_end + g, j] = U[i_end, j]
        end
    end

    #BOTTOM BOUNDARY (z = -Z_max): OUTFLOW
    # We iterate over every radial column (i) including the ghost cells we just filled!
    for i in 1:size(U, 1)
        for g in 1:ng
            # Copy bottom active cell to ghost
            U[i, j_start - g] = U[i, j_start]
        end
    end

    #TOP BOUNDARY (z = +Z_max): OUTFLOW
    for i in 1:size(U, 1)
        for g in 1:ng
            # Copy top active cell to ghost
            U[i, j_end + g] = U[i, j_end]
        end
    end
end

# HYBRID EOS from phase 4
const RHO_NUC = 2000.0  # The "Wall" (Nuclear Density). Real value ~2e14, scaled for this test.
const GAMMA_1 = 1.3333  # Soft gas (Radiation pressure) - Collapse phase
const GAMMA_2 = 2.5     # Stiff gas (Neutron degeneracy) - Bounce phase

# The Equation of State Function
# Returns: (Pressure, Sound Speed)
function equation_of_state(ρ, internal_E)
    # 1. Decide Stiffness based on density
    if ρ < RHO_NUC
        γ = GAMMA_1
    else
        γ = GAMMA_2
    end
    
    # 2. Calculate Pressure: P = (γ - 1) * ε
    # We add a floor to P to prevent vacuum errors
    P = max((γ - 1.0) * internal_E, 1e-10)
    
    # 3. Calculate Sound Speed: cs = sqrt(γ * P / ρ)
    cs = sqrt(γ * P / (ρ + 1e-20))
    
    return P, cs
end

# --PHASE 3: SOLVER ENGINE 
#(PART 1: RECONSTRUCTION)--
# 1. HELPER: Conserved (U) -> Primitive (W)
# We need this because we reconstruct [ρ, v, P], not Energy.
function get_primitive(U::StateVec)
    ρ = U[1]
    
    # Vacuum Safety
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
    
    # Floor Internal Energy
    if internal_E < 1e-10; internal_E = 1e-10; end
    
    # ASK THE EOS FOR PRESSURE
    P, _ = equation_of_state(ρ, internal_E)
    
    return SVector{5, Float64}(ρ, v_r, v_z, v_φ, P)
end

# 2. HELPER: Primitive (W) -> Conserved (U)
# We need to turn the result back into U for the flux solver
function primitive_to_conserved(W::SVector{5, Float64})
    ρ, v_r, v_z, v_φ, P = W
    
    γ = 1.3333
    kinetic = 0.5 * ρ * (v_r^2 + v_z^2 + v_φ^2)
    internal = P / (γ - 1.0)
    E = internal + kinetic
    
    return StateVec(ρ, ρ*v_r, ρ*v_z, ρ*v_φ, E)
end

# 3. THE SLOPE LIMITER (MinMod)
# This prevents the "slope" from creating new maxima/minima (oscillations).
# If the neighbors disagree on the slope direction, we assume it's flat (0).
function minmod(a::Float64, b::Float64)
    if a * b > 0.0 # Both slopes point the same way
        return sign(a) * min(abs(a), abs(b))
    else
        return 0.0 # Shock detected! Flatten the slope.
    end
end

# 4. RECONSTRUCTION (PLM)
# Calculates the state at the Left (L) and Right (R) side of an INTERFACE.
# Input: The cell center (i) and its neighbors (i-1, i+1)
function reconstruct_interface(U_minus, U_center, U_plus)
    # Convert all to Primitives
    W_minus  = get_primitive(U_minus)
    W_center = get_primitive(U_center)
    W_plus   = get_primitive(U_plus)
    
    # Calculate Slopes for each variable (ρ, v, P...)
    # We broadcast the minmod function across the 5 variables
    slope_L = W_center - W_minus # Slope on the left
    slope_R = W_plus - W_center  # Slope on the right
    
    # Apply Limiter
    slope_limited = map(minmod, slope_L, slope_R)
    
    # Project to the edges of the cell
    # Left State at interface i+1/2 (Right edge of cell i)
    W_L = W_center + 0.5 * slope_limited
    
    # For the Right State, we are conceptually looking at cell i+1.
    # In the actual loop, we typically reconstruct cell i to get W_L(i+1/2) and W_R(i-1/2).
    # But for a standard Godunov loop, we usually just need:
    # "Value at Right Face of Cell i"
    
    return primitive_to_conserved(W_L) 
end
# (PART 2: HLLC FLUX SOLVER)
# 1. HELPER: Calculate Physical Flux F(U) for a given state
# Flux = [ρv, ρv^2 + P, ρv*vz, ρv*vphi, (E+P)v]
# This describes "what is flowing" if we just had pure transport.
function get_flux_vector(U::StateVec, direction::Symbol)
    W = get_primitive(U)
    ρ, v_r, v_z, v_φ, P = W
    E = U[5]
    
    if direction == :r # Radial Flux
        v_n = v_r
        # Momentum flux: Pressure acts only in the normal direction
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
            ρ * v_n * v_r,      # Radial Momentum
            ρ * v_n * v_z + P,  # Vertical Momentum (+Pressure)
            ρ * v_n * v_φ,
            (E + P) * v_n
        )
    end
end

# 2. THE MAIN SOLVER
function flux_hllc(U_L::StateVec, U_R::StateVec, direction::Symbol)
    # A. Get Primitives
    W_L = get_primitive(U_L)
    W_R = get_primitive(U_R)
    
    ρ_L, v_r_L, v_z_L, v_φ_L, P_L = W_L
    ρ_R, v_r_R, v_z_R, v_φ_R, P_R = W_R
    
    # Select normal velocity based on direction
    if direction == :r
        v_L, v_R = v_r_L, v_r_R
    else
        v_L, v_R = v_z_L, v_z_R
    end
    
    # B. Calculate Sound Speeds
    # (Approximation: We use the P_L and P_R we just got from get_primitive)

    # Re-calculate Gamma for the Left state
    gamma_L = (ρ_L < RHO_NUC) ? GAMMA_1 : GAMMA_2
    cs_L = sqrt(gamma_L * P_L / ρ_L)

    # Re-calculate Gamma for the Right state
    gamma_R = (ρ_R < RHO_NUC) ? GAMMA_1 : GAMMA_2
    cs_R = sqrt(gamma_R * P_R / ρ_R)
    
    # C. Estimate Wave Speeds (S_L, S_R)
    # Simple Davis Estimate: Min/Max of eigenvalues
    S_L = min(v_L - cs_L, v_R - cs_R)
    S_R = max(v_L + cs_L, v_R + cs_R)
    
    # D. Handle Supersonic Cases (Optimization)
    # If all waves are to the right (Supersonic Flow Right)
    if S_L >= 0.0
        return get_flux_vector(U_L, direction)
    end
    # If all waves are to the left (Supersonic Flow Left)
    if S_R <= 0.0
        return get_flux_vector(U_R, direction)
    end
    
    # E. Calculate Intermediate Wave Speed (S_star)
    # This formula comes from the HLLC derivation
    num = P_R - P_L + ρ_L*v_L*(S_L - v_L) - ρ_R*v_R*(S_R - v_R)
    den = ρ_L*(S_L - v_L) - ρ_R*(S_R - v_R)
    S_star = num / den
    
    # F. Calculate Star State Fluxes
    # Determine which side of the contact wave we are on
    if S_star >= 0.0
        # We are in the "Left Star" region
        # Factor needed to compress the state
        factor = ρ_L * (S_L - v_L) / (S_L - S_star)
        
        # Construct U_star_L
        # The equation is: U*_k = factor * [1, S*, v_t, v_t, E/rho + (S* - v_n)(S* + P/rho(Sn-vn))]
        # But simpler: F*_L = F_L + S_L * (U*_L - U_L)
        
        # Let's build U_star_L directly
        # Mass: factor
        # Momentum Normal: factor * S_star
        # Momentum Transverse: factor * v_transverse (unchanged)
        # Energy: factor * (E_L/ρ_L + (S_star - v_L)*(S_star + P_L/(ρ_L*(S_L - v_L))))
        
        U_star_L = StateVec(
            factor,                               # Mass
            factor * (direction == :r ? S_star : v_r_L), # Mom R
            factor * (direction == :z ? S_star : v_z_L), # Mom Z
            factor * v_φ_L,                       # Mom Phi
            factor * (U_L[5]/ρ_L + (S_star - v_L)*(S_star + P_L/(ρ_L*(S_L-v_L)))) # Energy
        )
        
        F_L = get_flux_vector(U_L, direction)
        return F_L + S_L * (U_star_L - U_L)
        
    else
        # We are in the "Right Star" region (Same logic, but R)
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

# B. The Main Update Function
function hydro_update!(U_new, U, grid, dt) 
    dU = zeros(typeof(U[1,1]), size(U)) 
    
    # --- 0. CHECK CORE STATUS (Ignition Switch) ---
    # Get density at the very center (z=0, r=min)
    center_idx_r = grid.ng + 1
    center_idx_z = grid.ng + grid.Nz ÷ 2
    rho_center = U[center_idx_r, center_idx_z][1]
    
    # Logic: If core is dense (Neutron Star formed), turn on the Lightbulb.
    # Otherwise, zero luminosity.
    L_nu_current = (rho_center > 1500.0) ? 5000.0 : 0.0
    
    # Optional: Print when ignition happens (only once, technically difficult in a loop, so we skip the print)

    # --- 1. RADIAL FLUX LOOP ---
    for j in (grid.ng+1):(grid.ng+grid.Nz)
        for i in (grid.ng):(grid.ng+grid.Nr) 
            U_L = reconstruct_interface(U[i-1, j], U[i, j], U[i+1, j])
            U_R = reconstruct_interface(U[i+2, j], U[i+1, j], U[i, j])
            F = flux_hllc(U_L, U_R, :r)
            
            r_face = grid.r_centers[i] + 0.5 * grid.dr 
            Area = 2 * π * r_face * grid.dz
            
            if r_face > 1e-10
                if i >= (grid.ng+1) 
                    dU[i, j] -= F * (dt * Area / grid.volumes[i, j])
                end
                if (i+1) <= (grid.ng+grid.Nr)
                    dU[i+1, j] += F * (dt * Area / grid.volumes[i+1, j])
                end
            end
        end
    end

    # --- 2. VERTICAL FLUX LOOP ---
    for i in (grid.ng+1):(grid.ng+grid.Nr)
        for j in (grid.ng):(grid.ng+grid.Nz)
            U_L = reconstruct_interface(U[i, j-1], U[i, j], U[i, j+1])
            U_R = reconstruct_interface(U[i, j+2], U[i, j+1], U[i, j])
            F = flux_hllc(U_L, U_R, :z)
            
            r = grid.r_centers[i]
            Area = π * ((r + 0.5*grid.dr)^2 - (r - 0.5*grid.dr)^2)
            
            if j >= (grid.ng+1)
                dU[i, j] -= F * (dt * Area / grid.volumes[i, j])
            end
            if (j+1) <= (grid.ng+grid.Nz)
                dU[i, j+1] += F * (dt * Area / grid.volumes[i, j+1])
            end
        end
    end
    
    # --- 3. SOURCE TERMS ---
    g_r, g_z = calculate_gravity(U, grid)
    
    for j in (grid.ng+1):(grid.ng+grid.Nz)
        for i in (grid.ng+1):(grid.ng+grid.Nr)
            r = grid.r_centers[i]
            if r < 1e-10; r = 1e-10; end 
            
            u_curr = U[i, j]
            W = get_primitive(u_curr)
            ρ = W[1]
            v_r = W[2]
            v_z = W[3]
            v_φ = W[4]
            P = W[5]
            
            S_geom = (P + ρ * v_φ^2) / r
            
            S_grav_r = ρ * g_r[i, j]
            S_grav_z = ρ * g_z[i, j]
            S_grav_E = (S_grav_r * v_r) + (S_grav_z * v_z)
            
            # --- NEUTRINOS (Using dynamic L_nu) ---
            kinetic = 0.5 * ρ * (v_r^2 + v_z^2 + v_φ^2)
            E_int = u_curr[5] - kinetic
            
            # Pass L_nu_current to the function
            dE_nu = calculate_neutrino_source(ρ, r, E_int, dt, L_nu_current)
            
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

# --PHASE 4--
# part 1: gravity
function calculate_gravity(U, grid)
    Nr, Nz = grid.Nr, grid.Nz
    ng = grid.ng
    
    # We will store gravitational acceleration (g_r, g_z) for each cell
    # initialized to zero
    g_r = zeros(size(U))
    g_z = zeros(size(U))
    
    # Monopole Approximation: 
    # Treat the mass distribution as spherical shells to calculate potential (like CHIMERA/ALCAR).
    
    # 1. Map 2D (r, z) grid to 1D Spherical Shells
    # We create a temporary 1D array of mass shells
    R_max_diag = sqrt(grid.r_centers[end]^2 + grid.z_centers[end]^2)
    dr_shell = grid.dr # Resolution of shells
    N_shells = ceil(Int, R_max_diag / dr_shell) + 5
    
    mass_shells = zeros(N_shells)
    
    # Bin the mass from the 2D grid into the 1D shells
    for j in (ng+1):(ng+Nz)
        for i in (ng+1):(ng+Nr)
            r = grid.r_centers[i]
            z = grid.z_centers[j]
            rho = U[i, j][1]
            vol = grid.volumes[i, j]
            
            # Spherical radius
            r_sph = sqrt(r^2 + z^2)
            
            # Find which shell index this belongs to
            idx = floor(Int, r_sph / dr_shell) + 1
            if idx <= N_shells
                mass_shells[idx] += rho * vol
            end
        end
    end
    
    # 2. Integrate to find Enclosed Mass M(r)
    M_enclosed = cumsum(mass_shells)
    
    # 3. Calculate g_r and g_z for every cell
    for j in (ng+1):(ng+Nz)
        for i in (ng+1):(ng+Nr)
            r = grid.r_centers[i]
            z = grid.z_centers[j]
            r_sph = sqrt(r^2 + z^2)
            
            if r_sph > 1e-10
                idx = floor(Int, r_sph / dr_shell) + 1
                idx = min(idx, N_shells)
                
                # Gravity formula: g = -G * M / r^2
                # In our code units, G = 1.0
                M = M_enclosed[idx]
                g_mag = -1.0 * M / (r_sph^2)
                
                # Project onto axes
                g_r[i, j] = g_mag * (r / r_sph)
                g_z[i, j] = g_mag * (z / r_sph)
            end
        end
    end
    
    return g_r, g_z
end
#PART 3: NEUTRINO LIGHTBULB
function calculate_neutrino_source(rho, r, internal_E, dt, L_nu)
    
    # 1. Cooling (Always happens!)
    cooling_rate = 0.05 * rho^1.5 
    
    # 2. Heating (Only happens if L_nu > 0)
    heating_rate = 0.0
    
    # Heating only affects the "Gain Region" (Mantle), not the Core
    if r > 0.15 && L_nu > 0.0
        dist = max(r, 0.05)
        flux = L_nu / (dist^2)
        opacity = rho * 0.1
        heating_rate = flux * opacity
    end
    
    dQ = (heating_rate - cooling_rate) * dt
    
    # Safety floor
    max_cool = 0.1 * internal_E
    if dQ < -max_cool
        dQ = -max_cool
    end

    return dQ
end

# Phase 5 Visualization
function calculate_diagnostics(U, grid, t)
    # 1. Setup Accumulators
    total_mass = 0.0
    total_energy = 0.0
    kinetic_energy = 0.0
    shock_radius = 0.0
    max_density_grad = 0.0
    pns_mass = 0.0
    
    # 2. Loop over grid to sum up quantities
    for i in (grid.ng+1):(grid.ng+grid.Nr)
        # We only need a 1D slice (radial) for shock finding
        # But we need full 2D for mass/energy
        
        # Get geometry for this shell
        r = grid.r_centers[i]
        
        # Check for Shock Front (Look for steepest density drop)
        # We look at the equator (z=0, middle of z-axis)
        mid_z = grid.ng + grid.Nz ÷ 2
        rho_curr = U[i, mid_z][1]
        rho_next = U[i+1, mid_z][1]
        
        grad = (rho_curr - rho_next) # Simple gradient
        if grad > max_density_grad
            max_density_grad = grad
            shock_radius = r
        end
        
        for j in (grid.ng+1):(grid.ng+grid.Nz)
            u = U[i,j]
            vol = grid.volumes[i,j]
            
            # Mass = Density * Volume
            mass_cell = u[1] * vol
            total_mass += mass_cell
            
            # PNS Mass: Define "Remnant" as anything with rho > 10^10 g/cm^3
            # (In code units, let's say rho > 1000)
            if u[1] > 1000.0
                pns_mass += mass_cell
            end
            
            # Energy
            # E_tot = Internal + Kinetic + Potential
            # Note: U[5] is (Internal + Kinetic). We need to add Potential manually if not tracked.
            # For this simple diagnostic, let's just track Total Grid Energy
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

function print_radial_profile(U, grid)
    # Get the density along the equator (z = center)
    j_mid = grid.ng + grid.Nz ÷ 2
    
    # Create a simple ASCII bar chart
    println("\n--- Radial Density Profile at z=0 ---")
    max_width = 50
    
    # Determine scale factor (log scale helps see the shock)
    rho_max = 0.0
    for i in (grid.ng+1):(grid.ng+grid.Nr)
        rho = U[i, j_mid][1]
        if rho > rho_max; rho_max = rho; end
    end
    
    for i in (grid.ng+1):2:(grid.ng+grid.Nr) # Skip every other cell to save space
        rho = U[i, j_mid][1]
        r = grid.r_centers[i]
        
        # Logarithmic scaling for visualization
        val = (log10(rho + 1e-10) + 1) / (log10(rho_max + 1e-10) + 1)
        if val < 0; val = 0; end
        
        n_bars = floor(Int, val * max_width)
        bar = repeat("#", n_bars)
        
        if i == (grid.ng+1)
            @printf("r=%4.2f | %s  <-- CORE\n", r, bar)
        else
            @printf("r=%4.2f | %s\n", r, bar)
        end
    end
    println("-------------------------------------\n")
end

function plot_supernova(U, grid, step_count)
    # 1. EXTRACT DATA (Active Grid Only)
    # ----------------------------------
    # We initialize the map with the size of the ACTIVE grid (no ghost cells)
    density_map = zeros(grid.Nr, grid.Nz)
    
    # Fill the map
    for i in 1:grid.Nr
        for j in 1:grid.Nz
            # Access U using offset (ng+i) because U includes ghost cells
            rho = U[grid.ng+i, grid.ng+j][1]
            
            # Log scale is crucial for Supernovae (10^1 vs 10^15 density contrast)
            density_map[i,j] = log10(rho + 1e-10) 
        end
    end
    
    # 2. EXTRACT AXES (Corrected Slicing)
    # -----------------------------------
    # OLD ERROR: grid.r_centers[grid.ng+1:end] included ghost cells!
    # FIXED: Explicitly stop at (ng + Nr)
    
    rs = grid.r_centers[grid.ng+1 : grid.ng+grid.Nr]  # Length must match grid.Nr
    zs = grid.z_centers[grid.ng+1 : grid.ng+grid.Nz]  # Length must match grid.Nz
    
    # 3. GENERATE PLOT
    # ----------------
    # heatmap(x, y, z) maps:
    # x -> zs (Columns of the matrix)
    # y -> rs (Rows of the matrix)
    
    p = heatmap(zs, rs, density_map, 
        title="Supernova Density (Log10) at Step $step_count",
        xlabel="Z (Axis of Rotation) [km]",
        ylabel="R (Radius) [km]",
        color=:magma,
        aspect_ratio=:equal,
        clims=(-2, 3) # Locks the color scale so you can compare frames
    )
    
    # 4. SAVE
    filename = "supernova_step_$(lpad(step_count, 4, '0')).png" # 0010.png formatting
    savefig(p, filename)
    println(">> Plot saved: $filename")
end

# --test cases
function run_safety_checks(U, grid, t)
    # Flag to track if we are healthy
    is_healthy = true
    error_msg = ""

    # Loop through active cells
    for idx in eachindex(U)
        u = U[idx]
        
        # CHECK 1: Positivity (The "Duh" Check)
        if u[1] <= 0.0
            is_healthy = false
            error_msg = "Negative Density detected at time $t in cell $idx: $(u[1])"
            break
        end
        
        if u[5] <= 0.0
            is_healthy = false
            error_msg = "Negative Energy detected at time $t in cell $idx: $(u[5])"
            break
        end
        
        # CHECK 2: NaN / Inf (The "Numerical Explosion" Check)
        if any(isnan, u) || any(isinf, u)
            is_healthy = false
            error_msg = "NaN or Inf detected at time $t in cell $idx"
            break
        end
        
        # CHECK 3: Superluminal Velocity (The Einstein Check)
        # Even in Newtonian code, v > c (300,000 km/s) means numerical instability
        rho = u[1]
        vx = u[2]/rho
        vy = u[3]/rho
        vz = u[4]/rho
        v_mag = sqrt(vx^2 + vy^2 + vz^2)
        
        # In our code units, c is huge, but let's set a sanity limit
        # If velocity > 50,000 km/s (approx 10.0 code units?), warn us.
        if v_mag > 20.0 
            println("WARNING: High velocity detected ($v_mag) at $t")
        end
    end

    # If fatal error, STOP the simulation
    if !is_healthy
        println("!!! CRITICAL FAILURE !!!")
        println(error_msg)
        error("Simulation halted due to physics violation.") 
    end
end

function run_phase2_test()
    println("--- STARTING PHASE 2 VERIFICATION ---")
    
    # 1. Setup a tiny grid (10x10) for testing
    grid = create_grid(10, 10, 1.0, 1.0)
    Nr_tot = length(grid.r_centers)
    Nz_tot = length(grid.z_centers)
    
    # 2. Initialize Empty State
    # U = [Density, Mom_r, Mom_z, Mom_phi, Energy]
    U = fill(StateVec(0.0, 0.0, 0.0, 0.0, 0.0), Nr_tot, Nz_tot)
    
    # 3. SETUP TEST CASE: "Poke" the edges
    # We put specific values in the ACTIVE cells right next to the boundary
    # to see how they get copied/flipped into the Ghost cells.
    
    mid_z = Nz_tot ÷ 2
    i_left_active = grid.ng + 1      # The cell touching r=0
    i_right_active = grid.ng + grid.Nr # The cell touching R_max
    
    # Test Value Left: Moving LEFT towards axis (-100 velocity)
    # We expect the Ghost to move RIGHT (+100 velocity)
    U[i_left_active, mid_z] = StateVec(1.0, -100.0, 50.0, 0.0, 10.0)
    
    # Test Value Right: Moving RIGHT towards edge (+200 velocity)
    # We expect Ghost to also move RIGHT (+200 velocity)
    U[i_right_active, mid_z] = StateVec(1.0, 200.0, 50.0, 0.0, 10.0)
    
    println("\n[Before BCs]")
    println("Left Active Cell (r=$(grid.r_centers[i_left_active])): v_r = ", U[i_left_active, mid_z][2])
    println("Left Ghost Cell  (r=$(grid.r_centers[i_left_active-1])): v_r = ", U[i_left_active-1, mid_z][2])
    
    # 4. RUN THE BOUNDARY FUNCTION
    apply_boundary_conditions!(U, grid)
    
    # 5. VERIFY RESULTS
    println("\n[After BCs]")
    
    # Check Left (Reflective)
    v_active_L = U[i_left_active, mid_z][2]
    v_ghost_L  = U[i_left_active-1, mid_z][2]
    println("Left Active: $v_active_L")
    println("Left Ghost:  $v_ghost_L  <-- Should be FLIPPED (+100.0)")
    
    if v_ghost_L == -v_active_L
        println("LEFT BOUNDARY PASSED (Reflective)")
    else
        println("LEFT BOUNDARY FAILED")
    end

    # Check Right (Outflow)
    v_active_R = U[i_right_active, mid_z][2]
    v_ghost_R  = U[i_right_active+1, mid_z][2]
    println("\nRight Active: $v_active_R")
    println("Right Ghost:  $v_ghost_R  <-- Should be COPIED (+200.0)")
    
    if v_ghost_R == v_active_R
        println("RIGHT BOUNDARY PASSED (Outflow)")
    else
        println("RIGHT BOUNDARY FAILED")
    end
end
run_phase2_test()

function run_phase3_part_1_test()
    println("\n--- STARTING PHASE 3 TEST (Reconstruction) ---")
    
    # 1. Test Primitive Conversion
    # ρ=1, v_r=10.0, P=1.0 -> Check if E is correct
    U_test = StateVec(1.0, 10.0, 0.0, 0.0, 60.0) # KE=50, Internal=10 -> P should be ~3.33
    W_test = get_primitive(U_test)
    println("Primitive Conversion:")
    println("  Input U: $U_test")
    println("  Output W: $W_test (Expect P ≈ 3.33)")
    
    # 2. Test MinMod Limiter
    s1 = minmod(10.0, 20.0)
    s2 = minmod(10.0, -20.0)
    println("MinMod:")
    println("  (10, 20) -> $s1 (Expect 10.0)")
    println("  (10, -20) -> $s2 (Expect 0.0 - Shock Limit)")
    
    if s2 == 0.0
        println("Phase 3 Step 1 Passed")
    else
        println("Phase 3 Failed")
    end
end
run_phase3_part_1_test()

function run_flux_test()
    println("\n--- STARTING PHASE 3 PART 2 TEST (HLLC Flux) ---")
    
    # 1. Setup Left State (High Pressure)
    # ρ=1.0, P=1.0, v=0
    U_L = StateVec(1.0, 0.0, 0.0, 0.0, 2.5) # E = P/(γ-1) = 1.0/0.333 = 3.0 approx (using γ=1.4 for std test, but we keep 1.33)
    
    # 2. Setup Right State (Low Pressure)
    # ρ=0.125, P=0.1, v=0
    U_R = StateVec(0.125, 0.0, 0.0, 0.0, 0.25)
    
    # 3. Calculate Flux
    F = flux_hllc(U_L, U_R, :r)
    
    println("Left State:  $U_L")
    println("Right State: $U_R")
    println("Calculated Flux F: $F")
    
    # Check: Mass Flux (Index 1) should be positive (Flowing Left -> Right)
    if F[1] > 0.0
        println("Flux Direction Correct (Positive Mass Flow)")
    else
        println("Flux Direction Wrong")
    end
end
run_flux_test()

function run_phase3_part3_test()
    println("\n--- STARTING PHASE 3 PART 3 TEST (Time Loop) ---")
    
    # 1. Setup Grid and State
    grid = create_grid(20, 20, 2.0, 2.0)
    U = initialize_simulation(grid)
    apply_boundary_conditions!(U, grid) # Important! Ghost cells must be full
    
    # 2. Test Timestep
    dt = compute_timestep(U, grid)
    println("Calculated dt: $dt")
    
    if !isnan(dt) && dt > 0.0 && dt < 1.0
        println("Timestep Calculation Valid")
    else
        println("Timestep Failed (Got $dt)")
    end
    
    # 3. Test One Update Step
    U_new = deepcopy(U)
    hydro_update!(U_new, U, grid, dt)
    
    diff = norm(U_new[grid.ng+1, grid.ng+1] - U[grid.ng+1, grid.ng+1])
    println("Change after 1 step (Cell 1,1): $diff")
    
    if diff >= 0.0 # Just checking it didn't crash
        println("Update Step Completed without Error")
    end
end
run_phase3_part3_test()



# --MAIN SIMULATION LOOP--

# 1. Setup Simulation
println("Initializing Simulation (RK2)...")
grid = create_grid(50, 50, 2.0, 2.0)
U = initialize_simulation(grid)
apply_boundary_conditions!(U, grid)

# 2. Setup Memory & Time
t = 0.0
t_end = 0.35      # Let's run it a bit longer to see the shock travel far
step_count = 0

# We need TWO scratchpads for RK2
U_star = deepcopy(U)  # Intermediate state
U_new  = deepcopy(U)  # Final state

println("Starting Time Integration (SSP-RK2)...")
println("-------------------------------------------------------------")
@printf("%-10s %-15s %-15s %-15s\n", "Step", "Time", "dt", "Central Density")
println("-------------------------------------------------------------")

# 3. The RK2 Loop
while t < t_end
    # A. Calculate Timestep
    dt = compute_timestep(U, grid)
    if t + dt > t_end; dt = t_end - t; end
    
    # --- RK2 STEP 1: Predictor ---
    # U_star = U + dt * Flux(U)
    hydro_update!(U_star, U, grid, dt)
    
    # --- RK2 STEP 2: Corrector ---
    # U_new (temporary) = U_star + dt * Flux(U_star)
    # Note: We write the result into U_new temporarily
    hydro_update!(U_new, U_star, grid, dt)
    
    # --- RK2 STEP 3: Averaging ---
    # U_final = 0.5 * U_old + 0.5 * U_new_temporary
    for i in eachindex(U)
        U_new[i] = 0.5 * U[i] + 0.5 * U_new[i]
    end
    
    # B. Advance Time and Swap
    global U, U_new = U_new, U
    global t += dt
    global step_count += 1

    run_safety_checks(U, grid, t)
    
    # C. Diagnostics
    if step_count % 10 == 0 || t >= t_end
        #center_rho = U[grid.ng+1, grid.ng + grid.Nz÷2][1]
        #@printf("%-10d %-15.5e %-15.5e %-15.5f\n", step_count, t, dt, center_rho)
        #print_radial_profile(U, grid)
        #sleep(0.05)
        diag = calculate_diagnostics(U, grid, t)
        
        println("\n--- SIMULATION DASHBOARD (Step $step_count) ---")
        println("Time:          $(round(diag.time, digits=4)) s")
        println("Total Mass:    $(round(diag.mass, digits=4)) (Code Units)")
        println("Shock Radius:  $(round(diag.shock_r, digits=4)) km") 
        println("PNS Mass:      $(round(diag.pns_m, digits=4)) (Dense Core)")
        
        # Physics Interpretation for the Professor
        status = "Stalled"
        if diag.shock_r > 0.5; status = "Expanding!"; end
        if diag.pns_m > 1.5;   status = "Black Hole Risk"; end

        # Generate Plot
        plot_supernova(U, grid, step_count)
        
        println("Status:        [ $status ]")
        println("----------------------------------------------")
    end
end

println("-------------------------------------------------------------")
println("Simulation Complete!")


