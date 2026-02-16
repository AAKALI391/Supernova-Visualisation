(I fed my notes for the papers into AI to generate this plan)
This is the final **Master Plan** for your 2D Julia simulation. I have annotated every step with the specific **Source Material** provided (CHIMERA, ALCAR, CCSNe Thesis, Aksenov) so you know exactly where the math and logic originate.

---

### Phase 1: The Physics Foundation (Equations)

**1. The State Vector ()**

* **Source:** Derived from **[Aksenov & Chechetkin, Ch. 2]** regarding the standard conservation form of gas dynamics, and **[ALCAR Paper, Sec 2.1]** which defines the conserved variables for relativistic hydrodynamics (simplified here to Newtonian).
* **Plan:** For every cell , track:



**2. The System of Equations**

* **Source:** **[CHIMERA Paper, Eq. 1-4]** outlines the full conservation laws including gravity and neutrino source terms. **[Numerical CCSNe Thesis, Sec 2.2]** explicitly breaks down the Euler equations in curvilinear coordinates.
* **Plan:** Solve:


* **:** Centrifugal force terms (Crucial for the rotation effects discussed in **[CHIMERA]**).
* **:** Self-gravity (The "Monopole" approximation is detailed in **[CHIMERA, Sec 2.3]**).



---

### Phase 2: The Computational Architecture (Julia)

**3. Data Structures**

* **Source:** **[CHIMERA Paper]** emphasizes the "Ray-by-Ray" grid structure (), which we adapt here to Cylindrical () for simpler 2D arrays while retaining the axis of symmetry.
* **Plan:** Use `StructArrays` for memory locality (critical for HPC).
```julia
struct HydroGrid
    r::Vector{Float64}      # Radial cell centers
    z::Vector{Float64}      # Vertical cell centers
end

```



**4. Boundary Conditions**

* **Source:** **[Numerical CCSNe Thesis, Sec 3.4]** details "Ghost Cells" and boundary handling to prevent shock reflections that crash simulations.
* **Plan:**
* **Inner  ():** Reflective Boundary (Axis of symmetry).
* **Outer:** Outflow Boundary (simulating the vacuum of space).



---

### Phase 3: The Solver Engine (Godunov Method)

**5. Reconstruction (PLM)**

* **Source:** **[ALCAR Paper, Sec 2.3]** describes the spatial reconstruction needed for their transport code. **[Numerical CCSNe Thesis]** compares PLM vs. WENO, recommending PLM with limiters for stability in early versions.
* **Plan:** Use **Piecewise Linear Method (PLM)** with a Minmod limiter to interpolate cell-center values to interfaces.

**6. The Riemann Solver (HLLC)**

* **Source:** **[ALCAR Paper]** utilizes HLL-type solvers for their hydrodynamics module. **[Numerical CCSNe Thesis, Sec 3.2]** explicitly recommends **HLLC** over HLL because HLLC resolves the "Contact Discontinuity"—critical for seeing the iron/silicon interface separation.
* **Plan:** Implement **HLLC (Harten-Lax-van Leer-Contact)** flux calculation.

**7. Time Integration (SSP-RK2)**

* **Source:** **[Aksenov & Chechetkin]** discuss the CFL stability condition (). **[Numerical CCSNe Thesis]** recommends Strong Stability Preserving (SSP) Runge-Kutta methods to handle the stiff source terms of neutrino heating.
* **Plan:**
* 
* 



---

### Phase 4: The Physics Modules (The "Supernova" Parts)

**8. Equation of State (Hybrid)**

* **Source:** **[Numerical CCSNe Thesis, Eq. 2.14]** describes the "Hybrid EOS" used to approximate microphysics without running a full nuclear network.
* **Plan:**
* Low Density:  (Relativistic electrons).
* High Density ():  (Stiff Neutron Core).
* *Note:* This stiffness change creates the "Bounce" described in **[CHIMERA]**.



**9. Gravity (Monopole)**

* **Source:** **[CHIMERA Paper, Sec 2.3]** describes their "Multipole Gravity" solver. We will use the 0th moment (Monopole) as the simplest "accurate" starting point.
* **Plan:**
* 
* 



**10. Neutrino Heating ("Lightbulb")**

* **Source:** **[ALCAR Paper]** is entirely about neutrino transport. We simplify their "Gain Region" concept (Sec 3.1) into a parameterized source term. **[Budge & Fryer Paper]** also discusses the "neutrino pulse" which we are mimicking here.
* **Plan:**
* Cooling:  (Bremsstrahlung).
* Heating:  (Absorption).
* *Result:* This creates the convection/turbulence visualized in **[ALCAR, Fig 5]**.



---

### Phase 5: HPC & Visualization Strategy

**11. Parallelization**

* **Source:** **[CHIMERA Paper]** title is "A Massively Parallel Code." It describes domain decomposition (MPI), which we map to Julia's `Threads` and `CUDA` arrays.
* **Plan:** Use `CUDA.jl` to broadcast flux calculations across the grid.

**12. Visualization (Entropy)**

* **Source:** **[ALCAR Paper, Fig 11]** and **[CHIMERA Paper, Fig 12]** rely on **Entropy** plots to visualize the SASI (Standing Accretion Shock Instability).
* **Plan:** Calculate Entropy  and plot using `Makie.jl` to see the "mushroom clouds" (Rayleigh-Taylor instability) mentioned in **[Numerical CCSNe Thesis]**.

        # Re-calculate Gamma for the Left state
        gamma_L = (ρ_L < RHO_NUC) ? GAMMA_1 : GAMMA_2
        cs_L = sqrt(gamma_L * P_L / ρ_L)

        # Re-calculate Gamma for the Right state
        gamma_R = (ρ_R < RHO_NUC) ? GAMMA_1 : GAMMA_2
        cs_R = sqrt(gamma_R * P_R / ρ_R)