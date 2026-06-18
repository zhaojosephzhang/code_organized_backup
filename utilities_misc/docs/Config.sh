
#########################################
#  Pick compile-time options as needed  #
#  from this template.                  #
#########################################


#--------------------------------------- Basic operation mode of code

PERIODIC                                     # enables periodic boundary condistions
#NTYPES=6                                     # number of particle types 
RANDOMIZE_DOMAINCENTER                       # shifts the particle distribution randomly each step to reduce correlations of force errors in time
#RANDOMIZE_DOMAINCENTER_TYPES                 # can be used to set a zoom region via a particle type which is then never placed across large node boundaries
#LEAN                                         # selects a special 'lean' mode of code operation, which is optimized for aggressive memory saving
#LONG_X_BITS=2                                # can be used to reduce periodic box-dimension in x-direction relative to nominal box size
#LONG_Y_BITS=2                                # can be used to reduce periodic box-dimension in y-direction relative to nominal box size
#LONG_Z_BITS=1                                # can be used to reduce periodic box-dimension in z-direction relative to nominal box size
#GRAVITY_TALLBOX=2                            # this can be used to set-up gravity with two periodicity only in two of three dimensions
#TWODIMS                                      # restricts SPH formulation to two dimensions (for tests)
#ONEDIMS                                      # restricts SPH formulation to one dimension (for tests)
GADGET2_HEADER                               # allows reading of snapshots with GADGET-2/3 header format 
#SECOND_ORDER_LPT_ICS                         # treats second order LPT ICs generated with Adrian Jenkin's code


#--------------------------------------- Gravity calculation

SELFGRAVITY                                   # switch to enable self-gravity of particles (typically always on)
#FMM                                          # enables Fast Multipole Method instead of one-sided tree algorithm
MULTIPOLE_ORDER=3                            # sets the multipole order of Tree or FMM computations
EVALPOTENTIAL                                # computes gravitational potential besides force
#EXTRAPOTTERM                                 # this computes an extra multipole term for the potential which is not needed for the forces
#EXTRA_HIGH_EWALD_ACCURACY                    # this uses third-order instead of second-order Taylor expansion to interpolate Ewald corrections from table 
#ALLOW_DIRECT_SUMMATION                       # allows calculation of direct summation gravity force if only a tiny number of particles as active 
#EXTERNALGRAVITY                              # switches on inclusion of external gravitational potential
#EXTERNALGRAVITY_STATICHQ                     # example for a simple external potential due to a Hernquist halo
#EXTERNALGRAVITY_STATICNFW                    # external potential due to a NFW halo
#EXTERNALGRAVITY_KEPLERIAN                    # external keplerian potential

#--------------------------------------- TreePM Options

PMGRID=2048                                  # basic mesh size for TreePM calculations
#ASMTH=1.25                                   # sets the smoothing of the PM force and thus the split-scale between Tree/FMM force and PM force
#RCUT=6.0                                     # cut-off radius beyond which Tree or FMM evaluations are stopped in TreePM / FMM-PM
#NTAB=128                                     # size of short-range look-up table
#PLACEHIGHRESREGION=2                         # bitmask selecting the particle types that are used to define the location of a secondary PM mesh
#HRPMGRID=512                                 # dimension of high-res PM grid (optional, default is HRPMGRID=PMGRID)
FFT_COLUMN_BASED                             # uses a column-based FFT algorithm instead of the default slab-based one
#PM_ZOOM_OPTIMIZED                            # selects a communication strategy in the PM code that is better balanced for zoom simulations
#TREE_NUM_BEFORE_NODESPLIT=4                  # number of particles are are at most allowed in a tree node before it is split (can be 1)


#--------------------------------------- Time integration options

#TREEPM_NOTIMESPLIT                           # if this is activated, long-range and short-range gravity are time-integrated on a common timestep
#HIERARCHICAL_GRAVITY                         # enables hierarchical time integration of the gravity 
#FORCE_EQUAL_TIMESTEPS                        # this chooses a global timestep for all particles


#--------------------------------------- Treatment of gravitational softening

#INDIVIDUAL_GRAVITY_SOFTENING=4+8+16+32       # bitmasks which selects the particle type(s) which pick their softening class based on particle mass
NSOFTCLASSES=1                               # number of different softening classes
#ADAPTIVE_HYDRO_SOFTENING                     # makes SPH gas particles pick an adaptive gravitational softening proportional to their SPH smoothing lengths
#ADAPTIVE_HYDRO_SOFTENING_HSML                # set softening length of SPH particles equal to spatial resolution of hydro.

#--------------------------------------- SPH treatmeant and formulation

#REUSE_DENSITY_FROM_PREVIOUS_STEP             # does not recompute the density after application of source functions
#REUSE_HYDRO_ACCELERATIONS_FROM_PREVIOUS_STEP # does not recompute the pressure forces after application of source functions 
#PRESSURE_ENTROPY_SPH                         # enables the Hopkins (2013) pressure-entropy formulation
PRESSURE_ENERGY_SPH                          # enables the Hopkins (2013) pressure-energy formulation
#GAMMA=1.4                                    # sets the adiabatic index
#ISOTHERM_EQS                                 # selects an isothermal equation of state
#LE_GRADIENT                                  # use linear exact gradient (requires additional loop for gradient evaluation) 
IMPROVED_VELOCITY_GRADIENTS                  # use higher-order gradients of the velocities according to Hu et. al (2014)
#JEANS_PRESSURE_FLOOR                         # Introduces pressure floor to avoid artificial numerical fragmentation Hopkins et al. (2011)
JEANS_NONTHERMAL_ENERGY_FLOOR                # Introduces non-thermal energy floor to avoid artificial numerical fragmentation Hopkins et al. (2011)
SET_HSML_BY_NUMBERDENSITY                    # Use SPH particle number density to determine smoothing length.
#MINIMUM_HSML                                 # Introduces floor value for Hsml to avoid arbitrarily small timesteps
#MAXIMUM_HSML                                 # Introduces ceiling value for Hsml to avoid arbitrarily large number of neighbor
#CONVERT_MAXHSML_SPH_TO_TYPE=2                # Converts sph particle with maximum Hsml to type 2 to avoid strange behavior
CMB_TEMPERATURE_FLOOR                        # Introduces CMB temperature as floor value for gas specific energy
HEATING_LIMITER                              # Introduces high temperature cutoff for gas specific energy
WAKEUP                                       # wakeup neighbor in treebased timestep evaluation
#WAKEUP_SM09=4                                # Introduces timestep limiter (Saitoh & Makino 2009)


#--------------------------------------- SPH kernels

#CUBIC_SPLINE_KERNEL                          # uses the cubic spline kernel (default)
#QUARTIC_SPLINE_KERNEL                        # uses the quartic (M5) spline kernel
#QUINTIC_SPLINE_KERNEL                        # uses the quintic (M6) spline kernel
#WENDLAND_C2_KERNEL                           # use the Wendland C2 kernel from Dehnen & Aly 2012
WENDLAND_C4_KERNEL                           # use the Wendland C4 kernel from Dehnen & Aly 2012
#WENDLAND_C6_KERNEL                           # use the Wendland C6 kernel from Dehnen & Aly 2012
WENDLAND_BIAS_CORRECTION                     # reduces self-contribution for Wendland kernels according to Dehnen & Aly 2012


#--------------------------------------- SPH diffusion options

#TIMEDEP_ART_VISC                             # enables time dependend viscosity
#HIGH_ART_VISC_START                          # start with high rather than low viscosity
#NO_SHEAR_VISCOSITY_LIMITER                   # turns off the shear viscosity supression
#VISCOSITY_LIMITER_FOR_LARGE_TIMESTEPS        # limits the acceleration due to the viscosity  
ARTIFICIAL_CONDUCTIVITY                      # enables artificial conductivity
CONDUCTION_LIMITER                           # limit artificial conduction at shocks
RECONSTRUCT_FIELD                            # use reconstructed mid-point velocity for artificial viscosity
#RECONSTRUCT_FIELD_FOR_CONDUCTION             # use reconstructed mid-point velocity for artificial conduction
#CORRECT_SLOPELIMITER_FOR_CLOSED_PAIR         # Add a correction term to the slope limiter described in Frontiere et al. (2017)
BALSARA_SLOPE_LIMITER                        # use Balsara slope limiter
#VANLEER_MC_LIMITER                           # use van Leer's monotonized central limiter
#VANLEER_LIMITER                              # use van Leer's slope limiter
MINMOD_LIMITER                               # use minmod limiter


#--------------------------------------- Extra physics

#COOLING                                      # Enables radiative atomic cooling by hydrogen and helium
#STARFORMATION                                # Enables star formation with the Springel & Hernquist (2003) model

#--------------------------------------- Extra physics: SIDM

#SIDM                                         # Enables Self-Interacting Dark Matter
#ADAPTIVE_KERNEL_SUPPORT		      # Enables adaptive interaction kernel support lengths for SIDM
#NO_SCATTERING                                # Disables self-interactions while keeping kernel-support calculation
#SIDM_TEST				      # If we run the test simulation, we need to enable this 

#--------------------------------------- Extra physics: Super massive black hole

BLACK_HOLES                                  # Enables black holes
BH_SEED_FROM_FOF                             # Enables seeding of BHs
BH_REPOSITION_ON_POTMIN=16+32                # Enables reposition of BHs to local potential minimum
BH_MERGER                                    # Enables BH merger
OSAKA_SET_BH_HSML_BY_PARTICLE_NUMBER         # Sets the smoothing length of BH particles by the number of neighbor SPH.
OSAKA_BH_ACCRETION                           # Enables accretion to black hole
#NO_EDDINGTON_LIMIT                            # Disables Eddington limit for black hole accretion
BONDI_EAGLE_EOS                              # use EAGLE EoS for Bondi accretion
#BONDI_NO_ANGMOM_LIMITER                      # Disables angular momentum limiter for Bondi accretion
#TORQUE_LIMITED_ACCRETION                     # Use torque-limited accretion model instead of Bondi accretion
OSAKA_AGN                                    # Enables AGN feedback
AGN_KERNEL_WEIGHTED                          # Kernel-weighted probability for AGN feedback

#--------------------------------------- Extra physics: Osaka Feedback model

## ----- Master switches for cooling, star formation, and feedbacks
OSAKA_COOLSFR                                # Enables gas cooling and starformation using Grackle-3
#RELAX_ICS                                    # Disable cooling & FB but keep fields (for IC setup)
#ADIABATIC                                    # Disable cooling but keep FB (for testing FB modules)
#OSAKA_KSBASED_SF                             # Use Kennicutt-Schmidt type star formation law
#OSAKA_SCALED_DENSITY_SF                      # Use scaled density for star formation
#OSAKA_SF_FROM_NEUTRAL_GAS                    # Use neutral gas fraction for star formation
#OSAKA_COOLING_LIMITER                        # Prevents gas to cool by more than 50% per step
#OSAKA_VELOCITY_COOLING_STOP		      # Conditionally disables cooling for some gas particles
#OSAKA_ISRF                                   # Enables Photoionization and photoheating due to UV field of young stars
#OSAKA_NO_SELF_SHIELDING                      # Disable all forms of self-shielding (HI, HeI, H2I)
#OSAKA_SELF_SHIELDING                         # Enable self-shielding based on sobolev-like length scale
#OSAKA_ESFB				      # Enables early stellar feedback
#OSAKA_ESFB_HII_BUBBLE                        # Modifies the ESFB to make use of the HII bubble
#OSAKA_ESFB_IONIZATION                        # Enables photoionization due to the UV field of young stars
OSAKA_SNII				      # Enables Type-II SN Feedback
#OSAKA_METAL_ELEMENT_TRACE_SNII               # Enables SNII metal trace output
OSAKA_SNIA				      # Enables Type-Ia SN Feedback
#OSAKA_METAL_ELEMENT_TRACE_SNIA               # Enables SNIA metal trace output
OSAKA_AGB				      # Enables AGB Feedback
#OSAKA_METAL_ELEMENT_TRACE_AGB                # Enables AGB metal trace output
#OSAKA_AGB_OUTFLOW                            # Enables momentum kicks from AGB feedback
#OSAKA_CELIB_POPIII                           # Adds contribution from Pop-III stars to chemical evolution
OSAKA_CELIB_CHONIMF                          # use yield table derived with Chon IMF
SET_CELIB_METALLICITY_FLOOR                  # Sets the metallicity floor for CELib yield table
#OSAKA_KOBAYASHI_EOS                          # Enables the effective EoS by Kobayashi et al. (2020)

## ----- Metal (and dust) diffusion options
#OSAKA_METALSMOOTHING                         # Enables kernel weighted gas metallicity
OSAKA_METAL_FLOOR                            # Enables a floor value for metallicity
OSAKA_METAL_DIFFUSION                        # Enables diffusion of metals/dust
METAL_DIFFUSION_SECOND_ORDER_INTEGRATION     # integrate metal diffusion term in second order
OSAKA_DIFFUSE_INDIVIDUAL_METALS              # Option for verifying that the metallicity based model works well enough

## ----- Dust physics options
OSAKA_DUST                                   # Enables dust physics
#TWO_DUST_SPECIES                             # Dust physics differentiate between C and Si
#OSAKA_SPUTTERING                             # Enables thermal sputtering of dust
HIRASHITA2018                                # Enables new dust model featuring 30 dust size bins
#EARLY_TYPE_ICS                               # Initialize gas below certain temperature with Z=0.1Zsun and lognorm yield GSD
#LATE_TYPE_ICS                                # Initialize gas below certain temperature with Z=0.5Zsun and MRN GSD (D/Z = 1)
DUST_SIZE_BIN=30                             # Allows to modify the number of dust size bins for HIRASHITA2018
#OSAKA_H2_ON_DUST                             # Enables H2 formation on dust grains
#GRAIN_SIZE_INDEPENDENT_RATES                 # H2 formation rate and dust optical depth independent of grain size

## ----- Feedback options
### ---- Weighting scheme (mandatory, choose one)
#OSAKA_GEODESIC_DOME_WEIGHT                   # Modifies the feedback calculation to use geometrically weighted quantities
OSAKA_SPHERICAL_SUPERBUBBLE                  # Feedback quantities are solid angle weighted (+manifest momentum conservation)
#OSAKA_DENSITY_WEIGHTED_VALUE                 # Modifies the SN feedback calculation to use density weighted quantities
#OSAKA_ISOTROPIC_WIND                         # If set winds are launched in random directions
#OSAKA_RADIAL_DIRECTION_WIND                  # If set winds are launched away radially from the explosion

MAXNGB_BUBBLE=20                             # Maximum number of neighbors for spherical superbubble

### ---- Feedback model (optional, choose one, by default sedov-taylor velocity kick is used)
OSAKA_MECHANICAL_FB                          # Sets the SN feedback to induce mechanical feedback
#OSAKA_CONSTANT_WIND                          # Sets the SN feedback to launch winds with constant velocity
#OSAKA_KICK_ENERGY_CONSERVATION               # Sets the SN feedback to launch winds with energy conserving speed

### ---- Additional options for mechanical feedback (optional)
#OSAKA_VARIABLE_KINETIC_FB                    # Enables variable energy and momentum FB
#OSAKA_MECHANICAL_FB_SOLAR_Z                  # kick momentum is computed assuming solar metallcity
#OSAKA_NO_BOOST_BACK                          # disables the boost-back momentum input for SNe and AGB

### ---- Special feedback options (optional, choose one)
#OSAKA_COOLING_OFF                            # Disables cooling and star formation for wind particles
#OSAKA_HYDRO_INTERACTION_OFF                  # Disables hydrodynamics for wind particles
OSAKA_STOCHASTIC_THERMAL                     # Enables stochastic thermal feedback model

### ---- Stochastic thermal feedback options (optional)
#OSAKA_STOCHASTIC_THERMAL_BIPOLAR_WIND        # kick thermal wind particle to bipolar direction
OSAKA_HYDRO_INTERACTION_OFF_THERMAL_ONLY     # Disables hydrodynamics for particles subjected to stochastic thermal feedback
TIGRESS_HOT_WIND                             # Use TIGRESS wind model for thermal wind feedback
TIGRESS_HOT_WIND_FIXED_ETAENERGY             # Scales mass loading factor with SN specific energy to fix energy loading factor
OSAKA_METAL_WIND                             # Boost metallicity of wind particle using enrichment factor

### ---- Feedback energy, momentum, and radius (optional)
###         If none of OSAKA_CHEVALIER1974, OSAKA_OKU2022, or OSAKA_USE_HSML_FOR_SN_FEEDBACK is set, the default is to use
###         the Sedov-Taylor solution for the shock radius. If OSAKA_USE_HSML_FOR_SN_FEEDBACK is set, it overrides the shock 
###         radius computed by OSAKA_CHEVALIER1974 and OSAKA_OKU2022 if they are activated.
###         If OSAKA_MECHANICAL_FB is enabled, the default is to follow Hopkins et al. (2018) to set the
###         terminal momentum. This can be overridden by OSAKA_OKU2022. 
###         If OSAKA_HYDRO_INTERACTION_OFF or OSAKA_COOLING_OFF is enabled, the default is to use the Sedov-Taylor solution
###         for the duration of the feedback. This can be overridden by OSAKA_CHEVALIER1974.
#OSAKA_CHEVALIER1974                          # Sets the SN feedback to compute the shock radius according to Chevalier (1974)
OSAKA_OKU2022                                # Sets the shock radius & terminal momentum according to Oku et al. (2022)
OSAKA_USE_HSML_FOR_SN_FEEDBACK               # Modifies the SN feedback to use the SPH smoothing length for weighting
OSAKA_SET_STELLAR_HSML_BY_PARTICLE_NUMBER    # Sets the smoothing length of star particles by the number of neighbor SPH.
#OSAKA_MINMAX_NEIGHBOUR_NUMBER                # Introduces limits to the Number of Neighbors for SN feedback
#OSAKA_SN_ENERGY_LOWER_LIMIT                  # Warns the user if contribution from single Feedback events is too small
#OSAKA_Z_DEPENDENT_SNII_ENERGY                # modulates SNII energy depending on stellar metallicity

#---------------------------------------- Single/double precision and data types

#POSITIONS_IN_32BIT                           # if set, use 32-integers for positions  (default for single precision)
#POSITIONS_IN_64BIT                           # if set, use 64-integers for positions  (default for double precision)
#POSITIONS_IN_128BIT                          # if set, use 128-integers for positions (may only work on some systems)
DOUBLEPRECISION=1                             # if activated and set to 1, use double precision internally, for 2 use mixed precision, otherwise single precision
DOUBLEPRECISION_FFTW                         # if set, carries out FFTs in double precision, otherwise single precision
#USE_SINGLEPRECISION_INTERNALLY               # reduces default double precision for most internal computations to single precision
ENLARGE_DYNAMIC_RANGE_IN_TIME                # eextend the dynamic range of the integer timeline from 32 to 64 bits
#IDS_32BIT                                    # selects 32-bit IDs for internal storage (default)
#IDS_48BIT                                    # selects 48-bit IDs for internal storage
#IDS_64BIT                                    # selects 64-bit IDs for internal storage
#OUTPUT_IN_DOUBLEPRECISION                    # output files will be written in double precision


#---------------------------------------- Output/Input options

#INITIAL_CONDITIONS_CONTAIN_ENTROPY
#OUTPUT_VELOCITY_GRADIENT                     # output velocity gradients
#OUTPUT_PRESSURE_SPH_DENSITY                  # output energy weighted density used in pressure-entropy SPH
#OUTPUT_PRESSURE                              # output gas pressure (particle's pressure)
#OUTPUT_THERMAL_PRESSURE                      # output gas thermal pressure (pressure without pressure floor)
#OUTPUT_ENTROPY                               # output gas entropy
OUTPUT_TEMPERATURE                           # output gas temperature
#OUTPUT_CHANGEOFENTROPY                       # output rate of change of entropy
#OUTPUT_POTENTIAL                             # output gravitational potential
#OUTPUT_ACCELERATION                          # output total acceleration
#OUTPUT_TIMESTEP                              # output timesteps
#OUTPUT_DIVVEL                                # output velocity divergence
#OUTPUT_CURLVEL                               # output velocity curl
#OUTPUT_COOLHEAT                              # output actual energy loss/gain in cooling/heating routine
#OUTPUT_ISRF                                  # Enables output of Radiation field and Sobolev length fields
#OUTPUT_VISCOSITY_PARAMETER                   # output current viscosity parameter in SPH particle output (only for time-dependent viscosity)
#OUTPUT_DIFFUSIVITY                           # output gas diffusivity 
#OUTPUT_NON_SYNCHRONIZED_ALLOWED              # allow snapshot creation also at steps that are not fully synchronized
#OUTPUT_VELOCITIES_IN_HALF_PRECISION          # special option to store velocities in reduced precision
#OUTPUT_ACCELERATIONS_IN_HALF_PRECISION       # special option to store acclerations in reduced precision
#OUTPUT_COORDINATES_AS_INTEGERS               # special option to store coordinates as integers that are used internally
#POWERSPEC_ON_OUTPUT                          # computes a matter power spectrum when the code writes a snapshot output
ALLOW_HDF5_COMPRESSION                       # applies HDF5 loss-less compression to selected output fields
#REDUCE_FLUSH                                 # do not flush the I/O streams of the log-files every system step
#OUTPUT_REDUCED_SNAPSHOT                      # output reduced-size snapshot
GRID_FOR_ANALYSIS                            # do on-the-fly generation of gridded data for analysis
#OUTPUT_GRID                                  # output gridded data for analysis
OUTPUT_PROJECTION                            # output projected data for visualization
#OUTPUT_PROJECTION_HYDROGENCHEMISTRY          # output density-weighted hydrogen chemical species
#OUTPUT_PROJECTION_METALS                     # output column densities of each metal species
#OUTPUT_PROJECTION_VELOCITY                   # output projected velocity

#---------------------------------------- On the fly FOF groupfinder

FOF                                          # enable FoF output
FOF_PRIMARY_LINK_TYPES=2                     # bitmask, 2^type for the primary dark matter type
FOF_SECONDARY_LINK_TYPES=1+16+32             # bitmask, 2^type for the type(s) linked to nearest primary particle
#FOF_GROUP_MIN_LEN=32                         # minimum group length (default is 32)
#FOF_LINKLENGTH=0.2                           # linking length for FoF (default=0.2)
#FOF_ALLOW_HUGE_GROUPLENGTH                   # set if there are groups and subhalos with more than 2 billion particles in length


#---------------------------------------- Subfind

SUBFIND                                      # enables substructure finder
SUBFIND_HBT                                  # use previous subhalo catalogue instead of density excursions to define subhalo candidates
#SUBFIND_STORE_LOCAL_DENSITY                  # calculates local densities and velocity dispersions for all particles and stores them in snapshots
#SUBFIND_ORPHAN_TREATMENT                     # creates special snapshots with formerly most bound particles


#---------------------------------------- Merger tree code

MERGERTREE                                   # enables on-the-fly calculation of descendants, and merger tree construction from group catalogues


#---------------------------------------- On-the-fly lightcone creation

#LIGHTCONE                                    # master option for lightcone output creation
#LIGHTCONE_PARTICLES                          # produces particle lightcones
#LIGHTCONE_MASSMAPS                           # produces mass shells on the lightcone
#LIGHTCONE_PARTICLES_GROUPS                   # computes groups for particles buffered on the lightcone
#LIGHTCONE_OUTPUT_ACCELERATIONS               # stores accelerations for particles on lightcone
#LIGHTCONE_IMAGE_COMP_HSML_VELDISP            # option for computing densities and smoothing length for lightcones in postprocessing
#REARRANGE_OPTION                             # special option to reorder lightcone data in mergertree order


#--------------------------------------- IC creation
 
#NGENIC=256                                   # generate cosmological ICs, set NGENIC to the FFT grid size used for IC generation
#NGENIC_2LPT                                  # applies 2LPT instead of just Zeldovich approximation
#CREATE_GRID                                  # start with a regular Cartesian DM particle grid, instead of reading a glass file (for NGENIC)
#GENERATE_GAS_IN_ICS                          # add SPH particles to created or read dark matter only ICs
#SPLIT_PARTICLE_TYPE=4+8                      # specifies particle types to be split if GENERATE_GAS_IN_ICS is activated
#NGENIC_FIX_MODE_AMPLITUDES                   # when activated, this leaves the mode amplitudes at sqrt(P(k)), instead of sampling from a Rayleigh distribution
#NGENIC_MIRROR_PHASES                         # if this is activated, all phases are turned by 180 degrees
#NGENIC_TEST                                  # can be used to create ICs, measure the power spectrum, and then stop


#----------------------------------------Parallelization options

#IMPOSE_PINNING                               # enables pinning of MPI processes to CPU cores
#IMPOSE_PINNING_OVERRIDE_MODE                 # tries to do the pinning even if a prior pinning is detected
#PRESERVE_SHMEM_BINARY_INVARIANCE             # preserve binary invariance of results despite machine weather, at the price of more tree walk overhead 
EXPLICIT_VECTORIZATION=512                   # use AVX at selected places in SPH kernels through the vectorclass C++ library
#SIMPLE_DOMAIN_AGGREGATION                    # this is an experimental modification of the domain decomposition algorithm (can either help or harm performance)
#MAX_DOMAIN_COST_FACTOR=0.02                  # reduce the cost factor of sparsely loaded timebins
USE_GENERIC_COMM_FOR_TREETIMESTEP            # use generic communication pattern for tree-based timestep to reduce memory usage
REFRESH_NGBNODE_INFO                         # regularly refresh neighbor node info without waiting for tree rebuild

#---------------------------------------- MPI related settings

#NUMBER_OF_MPI_LISTENERS_PER_NODE=2           # set such that the number of MPI-ranks per node and listener is maller than MAX_NUMBER_OF_RANKS_WITH_SHARED_MEMORY 
#MAX_NUMBER_OF_RANKS_WITH_SHARED_MEMORY=64    # default is 64, but can also be set to 32
#NUMPART_PER_TASK_LARGE                       # set this if the number of particles per task is so large that more than 2 GB are comprised just by particle data
#USE_MPIALLTOALLV_IN_DOMAINDECOMP             # replaces hypercube communication in domain particle exchance with a single MPI_Allgatherv (can be less stable)
#USE_CUSTOM_ALLREDUCE_IN_DOMAINDECOMP         # replaces MPI_Allreduce in domain decomposition with a custom implementation
#MPI_HYPERCUBE_ALLGATHERV                     # if your MPI-library uses too much internal storage for MPI_Allgatherv, this uses a hypercube as a work-around
MPI_MESSAGE_SIZELIMIT_IN_MB=3000              # limit the message size of very large MPI transfers
#MPI_HYPERCUBE_ALLTOALL                       # use a robust hyercube for MPI_Alltoall instead the native algorithm if the MPI library
#MPI_ISEND_IRECV_ALLGATHERV                   # uses asynchronous communication instead of synchronous communication in hypercube pattern (can be less stable)
MPI_ISEND_IRECV_ALLTOALL                     # uses asynchronous communication instead of synchronous communication in hypercube pattern (can be less stable)
ISEND_IRECV_IN_DOMAIN                        # uses asynchronous communication instead of synchronous communication in hypercube pattern (can be less stable)
#MPI_THREE_STAGE_ALLTOALLV                    # carry out the MPI_Alltoallv in three stages to reduce the number of concurrent MPI requests
#NUM_LOCAL_RANKS_THREE_STAGE_ALLTOALLV=8      # number of local ranks to be used in the three-stage MPI_Alltoallv
#ALLOCATE_SHARED_MEMORY_VIA_POSIX             # if this is set, do use POSIX directly to allocated shared memory instead of MPI-3 calls
#REFRESH_SHMEM_FOOTPRINT                      # refresh shared memory usage before domain decomposition
#REFRESH_SHMEM_FOOTPRINT_AGGRESSIVE           # aggressively refresh shared memory usage at the highest active timebin


#---------------------------------------- Testing and Debugging options

#HOST_MEMORY_REPORTING                        # reports after start-up the available system memory by analyzing /proc/meminfo (active by default on Linux)
#ENABLE_HEALTHTEST                            # can be used to enable some auto-checking of the machine you're running on
#DEBUG                                        # enables core-dumps in case MPI_Init() has disabled them
#DEBUG_ENABLE_FPU_EXCEPTIONS                  # tries to enable FPU exceptions so that a bad floating point operation triggers a core dump
#DEBUG_SYMTENSORS                             # carries out a few unit tests related to the tensor algebra routines of the code
#FORCETEST=0.001                              # calculates for given fraction of particles direct summation forces to check accuracy of tree force
#FORCETEST_FIXEDPARTICLESET                   # if this set, always the same particle receive a force accuracy check during a run
#FORCETEST_TESTFORCELAW=1                     # special option for measuring the effective force law, can be set to 1 or 2 for TreePM+HighRes
#VTUNE_INSTRUMENT                             # outputs auxiliary info to simplify Vtune performance analysis
#DEBUG_MD5                                    # make MD5 check sum routines available for debugging and code development
#SQUASH_TEST                                  # special check-option for code development
#DOMAIN_SPECIAL_CHECK                         # special check-option for code development
#RECREATE_UNIQUE_IDS                          # before carrying out the ID uniqueness test, this sets new IDs (e.g. to fix broken ICs)
#NO_STOP_BELOW_MINTIMESTEP                    # do not stop when the code wants to go below a prescribed minimum timestep
#TILING=2                                     # duplicate an IC in each dimension for scaling tests
#DO_NOT_PRODUCE_BIG_OUTPUT                    # for scaling tests, disable the writing of restart files and snapshot dumps
#MEASURE_TOTAL_MOMENTUM                       # special test option for code development
#SPECIAL_ONTHEFLY_ANALYSIS                    # performs an on-the-fly analysis defined by user (1. Keplerian 2. Cold Blob 3. Zeldovich)
#SPECIAL_POSTPROCESS_ANALYSIS                 # performs an post-process analysis defined by user (1. Sedov)
#EWALD_TEST                                   # a development test for the Ewald tables
#STOP_AFTER_STEP=10                           # ends a simulation after the specified timestep (to simplify scalability tests)
#TREE_NO_SAFETY_BOX                           # when set, this disables the geometric 'near node' protection
#USE_GSL_RANLUX_RNG                           # use GSL's 2nd gen RANLUX instead of Mersenne Twister random number generator.
#NO_USE_SIMD_INTRINSIC                        # do not use SIMD intrinsic operation (for Apple silicon)
#SCALING_FROM_SNAPSHOT                        # when set, avoid some error when running from snapshot with subgrid physics
#DISABLE_FETCH_OPTIMIZATION                   # disable optimization for comparison of computational speed
STDOUT_TIMEBINS                              # output timebins also to standard output
STDOUT_TIMESTEP_CRITERIA                     # output hydro timestep criteria also to standard output 
#KEEP_BACKUP_RESTART_FILES                    # do not delete backup restart files (default behavior for the original GADGET-4)
