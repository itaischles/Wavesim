"""
Physical constants used throughout the FDTD engine.
All values in SI units.
"""

C0   = 299792458.0      # speed of light, m/s
EPS0 = 8.8541878e-12    # vacuum permittivity, F/m
MU0  = 1.2566370e-6     # vacuum permeability, H/m
ETA0 = 376.730313       # free-space impedance, Ω

# Particle constants (CODATA 2018), used by wavesim_solver.particles.
Q_E  = 1.602176634e-19  # elementary charge, C
M_E  = 9.1093837015e-31 # electron mass, kg
M_P  = 1.67262192369e-27  # proton mass, kg
AMU  = 1.66053906660e-27  # atomic mass unit, kg
