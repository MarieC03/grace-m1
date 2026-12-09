Harry spectral tables in five-species grey M1
===========================================

The 23 November 2026 SFHo and DD2 releases supply both ILD moments with HDF5
shape (272,35,35,35). Each charge has 136 triangular energy pairs on a
16-bin grid. The 14 November releases lack these complete arrays. Startup
checks both shapes when tabulated decay is requested.

Provider selection
------------------

``m1.eas.weakhub_format: auto`` detects spectral versus historical grey HDF5
schemas during setup. Each MPI rank retains its selection until the tables
are finalized. An unreadable file during automatic selection is an error.
``pair_treatment: auto`` chooses evolved partners for spectral tables
and the historical standard treatment otherwise. Explicit historical modes
remain available with the historical providers. Harry tables require a
five-species pair-kernel build, leptonic EOS, ``dilute_muon_cc_target: true``,
``add_ele_contribution: true``, and ``dilute_muon_suppression: false``. The
baryonic EOS must be electron-free and consistent with the rate tables.
For these releases use the corresponding
``sfho_compose_noele_0-5ye.h5`` or ``dd2_compose_noele_0-5ye.h5`` with
the matching November lepton file. Harry used the electron-inclusive
CompOSE files to obtain nuclear quantities during rate generation.
With the 13 November lepton tables and the electron-free baryon tables,
set ``eos.leptonic.add_photon_gas: true`` for LTE photon pressure,
specific energy and entropy. The option defaults to false for existing
EOS combinations, which can already contain photons. The photon free
energy is independent of charge and leaves the lepton chemical potentials
unchanged. The 13 November SFHo lepton file is unsuitable for cold,
dense stellar evolution even with linear interpolation. Its native
electron specific energy decreases across some temperature intervals,
making temperature recovery from energy ambiguous. For cold SFHo
tests use the electron-free baryon table with the photon-inclusive
ken_v3 lepton EOS, electron contributions enabled and
``eos.leptonic.add_photon_gas: false``. The choice of lepton EOS changes
the chemical potentials used in charged-current detailed balance.
The ken_v3 SFHo EOS spans Ymu = 0.0005 to 0.2. The active November 23
muon CC table ends at Ymu = 0.1 and T = 100 MeV. Cold closed boxes
starting with zero neutrinos at 1 MeV can also require many rejected
source steps even inside both tables. A short cold-star evolution and
small conservation errors alone do not establish head-on coverage.
At 1e11 g/cm3, 20 MeV, Ye = 0.1 and
Ymu = 0.0005 the 13 November Hermite free-energy interpolant yields a nonmonotonic
specific energy and an ambiguous temperature. The native muon entropy
also disagrees with the ideal-gas reference in this regime. The linear
interpolant still uses the supplied entropy and chemical potentials.
CC and ES lookups convert the evolved rest-mass density to the
release convention at fixed baryon number, using the loaded EOS baryon mass.
GRACE reads each rate process on its own axes. For different baryon and
lepton resolutions the EOS uses native, regular logarithmic density and
temperature coordinates for each component. The lepton axes must cover the
baryon domain in an identifiable unit convention. Equal-resolution legacy
tables retain their row registration. The charge grids have independent sizes.

``harry_decay_source: table`` is the default for this provider. For controlled
comparisons only, ``harry_decay_source: spectral`` explicitly substitutes the
existing analytic spectral decay kernel. This is a mixed-provider model, not
validation of Harry's ILD table. The ``muon_decay`` master switch is unchanged.
``guo_response_table`` gives the path to the author's ``S_Table_Tv.dat`` for NN
bremsstrahlung; it is not included in the WeakHub HDF5 files.

Physics conventions
-------------------

The reader interpolates opacities and Phi0 in their stored natural-log units.
Charged-current raw absorption is converted to stimulated absorption before
grey averaging, using stable logarithmic factors. Emission is reconstructed
from the charged-current equilibrium chemical potential. The dilute-muon
potential regularization applies to the reaction target; EOS thermodynamics
are unchanged. Grey FD normalization uses the continuum moments, while the
rate integrals use the supplied finite energy grid. This is a grey closure,
not a multi-group Boltzmann evolution.

FD2 and FD3 for this provider use fixed-cost Chebyshev evaluations of the
scaled integrals with reflection identities for positive degeneracy. The
historical provider's approximate fits remain unchanged. This avoids amplifying
their small normalization/mean-energy errors near muon thresholds. Tests use
independently generated high-precision values, and the separate CC audit uses
adaptive integration rather than the production coefficients.

The supplied raw opacity floor is 1e-300. Logarithmic arithmetic prevents
intermediate overflow but cannot recover information lost below this floor.
Strong-degeneracy tests of arithmetic finiteness do not establish physical
accuracy when detailed balance amplifies a floored absorption coefficient.

Thermal pairs include electron, muon and tau flavours. Pair kernels enter the
existing conservative reaction contraction with Phi0/2 (the angular-average
convention of WeakHub Eq.45). The tau field represents nu_tau+antinu_tau;
opacities are averaged rather than multiplied by the species count twice.
The current isotropic pair and decay models use Phi0. The reader checks the
shapes of their companion Phi1 datasets without allocating their values.
The four raw absorption arrays supply only charged-current reactions.
Elastic scattering uses six energy spectra at (rho, T, Ye+Ymu). The tau
opacity is the arithmetic mean of its two spectra. Guo's response supplies
the NN kernel on the fly. Detailed balance relates the microscopic kernels.
The grey emissivity and loss are separate contractions with the evolved
partner occupations, including final-state blocking.

Bounds and validation limits
---------------------------

Active CC lookups reject out-of-domain compositions instead of combining a
clamped opacity with chemical potentials from another state. Below the
flavour's density/temperature threshold CC is zero, following the supplied
reader. Upper density/temperature violations are errors. Pair/ILD kernel
thermodynamic bounds and finite-grid realizability are checked explicitly.

The Guo response domain is T=2..50 MeV, free-nucleon density=1e-4..1 fm^-3,
Yp=0..0.5, and omega approximately 0.0501..398.1 MeV. As in Harry's supplied
routine, its contribution is zero outside that support. This can omit NN
emission in hot or dilute matter and at high pair energies. It must be
reported in comparisons; it is not an extrapolation or a proof of BNS-wide
accuracy.

Validation records, source snapshots, EOS/data provenance and comparisons
are archived in GRACE_runs/HOTTOV_5spec/harry_tables_20261117. Mixed-provider
closed-box runtimes are source-update timings, not full GRACE/BNS step costs.
The follow-up EOS/source/independent-CC audit is archived under
GRACE_runs/HOTTOV_5spec/cc_boundary_solver_20261118. Numerical fixes do not
extend the thermodynamic coverage of the supplied EOS or interaction tables.

To validate the November 23 files, configure a test build with
``-DGRACE_HARRY_RELEASE_DIR=/path/to/releases`` and run
``ctest --output-on-failure -R harry_release`` in the build directory. Both
files must be present with their published campaign checksums. The ordinary
synthetic reader tests run independently of the availability of these files.

Pair and atmosphere boundary policy
----------------------------------

For electron-positron pairs, GRACE holds the amplitude at the nearest
tabulated electron degeneracy when the nonnegative physical value lies
outside the grid (0.05 to 100 in this release). The inverse/forward ratio
uses exp[-(E+Eprime)/T] at the actual matter temperature. This preserves the
LTE fixed point. The absolute rate beyond either face is an approximation.
Negative degeneracy and out-of-range matter temperature are rejected. The reader
does not reproduce every boundary approximation in Harry's supplied reader.
For electron-positron pairs, his non-debug reader sets the kernel to zero
below its temperature minimum, clamps higher temperature and electron
chemical degeneracy, and uses the clamped temperature in detailed balance.
For tabulated ILD GRACE follows Harry's non-debug evaluator. A temperature
or either charged-lepton degeneracy below its minimum gives a zero ILD
kernel for both charges. An upper excursion uses the maximum of the
affected axis in both the lookup and detailed-balance exponent. These
edge prescriptions approximate the rate outside the tabulated domain.
The other reactions keep their own domains. The in-domain exponent for
mu-minus decay is (mu_mu - mu_e - E1 - E2)/T. The mu-plus channel reverses
the chemical-potential difference.

True GRACE atmosphere cells already bypass the rate calculation: below
rho_fl*(1+atmo_tol), ordinary rates are floored and PAIR_ACTIVE is zero.
With the campaign's positive hot-TOV rho_cut, initial data below that cut are
written as atmosphere; the remaining stellar cells start at T=20 MeV. Thus
cold atmosphere alone does not imply startup failure. Non-atmosphere cells
near interfaces or during evolution can still leave the pair domain and
will be rejected. A later channel-specific boundary extension must preserve
other active channels and use a consistent state for each forward/inverse
reaction pair. Silently disabling the entire thermal network is inappropriate.

Radiation-spectrum selection
----------------------------

With ``fermi_fofc: true``, the reconstructed faces and the predicted transport
update use the same finite energy support as the evolved pair spectra.
At fixed comoving number, the minimum energy comes from filling bins from
the bottom up. A constant occupation gives the maximum mean energy of a
positive-temperature Fermi spectrum. The limiter can correct a shared flux.
An IMEX stage can also leave this domain through its source combination.

For stiff hot-star tests, an experimental split update is available::

   evolution:
     time_stepper: imex_split

In ``imex232``, the second stage adds approximately 2.414 times the first
implicit exchange to its transport predictor. In a loss-only cell this
can exhaust the incoming radiation when the first solve removes more than
41.4 percent. The atmosphere reset then replaces both moments and zeros
the flux. A positive mean can also exceed the spectral fit range. For the
November 23 grid the largest positive-temperature mean is 296.16 MeV,
the ratio of the third and second quadrature moments for constant occupation.

Iterated ARS update
~~~~~~~~~~~~~~~~~~~

For five evolving species with Harry rates, evolved pairs, pair annihilation
and table or spectral muon decay, rebuild the pair-kernel executable and use
the following settings in an existing Harry input::

   evolution:
     time_stepper: imex232
     cfl_factor: 0.2
     ars_source_limiter: auto
     ars_positive_predictor: false
   m1:
     eas:
       implicit_opacity: auto

Merge those keys into the existing sections. Both auto selections are
defaults. Harry's standard five-species setup now iterates opacities and
enables conservative source limiting. The older ``imex232_limited`` name
continues to enable that limiter. Select ``implicit_opacity: frozen`` with
``imex232`` and the automatic limiter to reproduce the original method.
For controlled comparisons, quote ``"off"`` or ``"on"`` to override the
limiter independently in a supported setup. Startup prints both choices.
Other time steppers retain their existing integration.

The original frozen method evaluates the grey opacities from the incoming
stage spectrum and holds them fixed
while solving for the outgoing radiation. In a stiff cell the comoving
mean energy J/n can change substantially during that solve. Even a small
number residual for fixed rates can then give a large error in composition.

The updated method keeps the two ARS implicit stages. In each active Harry
cell it interpolates the energy bins once per solve and reweights CC energy
and number absorption and elastic scattering at each distinct trial
spectrum, including Jacobian probes. The number balance correction includes
the derivative of the weighted opacity at fixed J. The final residual uses
the updated spectrum. Matter, emissivities and degeneracy parameters stay
fixed within each solve. This remains a grey approximation.

Write g = 1 - 1/sqrt(2). If the second predictor fails the composition
or finite-spectrum check, GRACE tries smaller weights w on the entire
first exchange, including matter feedback. It applies the same change to
the final combination and gives the second solve (1 - g w) times the
timestep. The ordinary weight is (1 - g)/g. Shared transport fluxes are
unchanged. The check uses the previous velocity and the usual flux cap.
It cannot guarantee primitive recovery or repair arbitrary transport
errors. GRACE stops if none of the sampled weights is admissible.
Profiling builds record the affected mass and cell count in
``ars_weights_rank*.dat``. The grey correction uses six auxiliary doubles
per cell. Five-species pair builds also allocate four for the Harry rate
state and ARS weight, totaling 80 extra bytes per cell including ghosts.

If transport alone makes the predictor inadmissible, the optional
``ars_positive_predictor: true`` uses g and 1-g as transport weights.
This changes the explicit stability polynomial. Recheck stability with
the intended grid and spacetime evolution. Limiting and frozen matter
can reduce the observed order. The method has no demonstrated uniform
second-order accuracy in stiff matter.

Run ``harry_validation`` with a real Harry parfile and the filter
``[harry_implicit_opacity]`` to check weight selection, spectral averages,
the number derivative and the implicit residual against fresh rate
evaluation. On the 20 MeV Z4/WENOZ star with spacing 0.25, the mass-weighted
muon loss at code time 0.3 was 8.6305e-5 at CFL 0.2 and 8.6929e-5 at
CFL 0.1. No source weight reduction occurred in these short runs. At
CFL 0.2 the first sampled loss exceeded the refined estimate by about
20 percent. Check transients as well as endpoints.
The external regression uses ``test/configs/harry_hot_ars.yaml`` and
``test/check_harry_ars.py`` to check both samples, stage traces and
the integrated lepton family budgets.

Historical grey and analytic rates
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With ``temperature_correction: false`` the ordinary grey rates are independent
of the radiation iterate at fixed matter. Automatic mode keeps those rates
fixed. With the correction enabled, the solver divides out the incoming
factor and applies the factor at the trial comoving mean. It updates electron
flavor absorption and scattering, and only scattering for the aggregate
heavy species. Muon flavor rates retain the historical prescription.
The optional emission correction follows the trial factor when supported.
Evolved pair and decay kernels continue to use their existing partner model.

The connected solve includes the correction in Newton and the number
balance projection. The ordinary single-species solve instead solves a
scalar consistency equation around the fixed-rate implicit update. Every
trial starts from the same incoming moments. The explicit thin-cell option,
if compiled, still uses its existing thin-cell update for a trial.
Historical equilibrium, lagged and single-pass partner comparisons and
vacuum decay with emission correction retain frozen rates in automatic
mode, with a warning. Harry runs with all thermal channels disabled also
retain frozen rates. Explicit ``iterated`` rejects unsupported combinations.
For five evolving species with evolved pairs, pair annihilation and spectral
decay, automatic limiting also protects the iterated historical rates. The
historical pair grid uses the continuum Fermi bound in the predictor check.
An implicit update of the correction does not change the underlying grey
spectrum model. Check timestep convergence separately for each provider.

Split updates
~~~~~~~~~~~~~

``imex_split`` advances collisions and matter feedback for half a timestep,
advances transport for the full timestep with SSPRK3, then repeats the
collision half step with refreshed matter. Both collision solves use
backward Euler with matter frozen during the solve. The coupled update is
first order in time. Check timestep convergence of composition and fluxes,
particularly in opaque matter. The same spectral bounds, atmosphere floors
and table domains apply.

Both split steppers are GRACE operator compositions. Neither has an ARS
Runge--Kutta tableau. They use the ordering of Strang splitting. Increasing
``evolution.split_source_substeps`` from its default of one subdivides each
collision half step while keeping the transport CFL fixed.

The experimental five-species alternative uses the same transport step::

   evolution:
     time_stepper: imex_split2
     split_source_substeps: 1
     cfl_factor: 0.2

For each collision interval of duration h, form C from two refreshed
backward Euler steps of h/2 and F from four of h/4. Accept
``F + theta (F - C)`` with one weight for all radiation and matter changes.
The full correction cancels the leading local error on smooth trajectories.
Both paths use even counts because the lagged grey mean energy can alternate
around its fixed point. An earlier one-step versus two-step extrapolation
amplified that oscillation. The even choice is empirical and has no general
stability guarantee.

The correction is bounded relative to the fine-path energy and number
scales. A failed composition or radiation admissibility check selects F.
The radiation check uses the velocity from the last fine input. Ordinary
primitive recovery and table restrictions still apply. Floors, limiting,
stiff initial layers and interpolation can reduce the observed order.
There are twelve implicit solves per transport step at the default substep
count, compared with two for ``imex_split``. Use a five-species build with
pair kernels, evolving matter and without the photon transport species.
The EOS photon gas is independent of this build choice.

The optional ``harry_validation`` filters ``[harry_time_reference]`` and
``[harry_smooth_order]`` use a real Harry setup with table decay. An
adaptive RK4 integration evaluates the same instantaneous rate model in
stationary matter, eliminating matter using the conserved totals. This
checks the time discretization independently of the implicit solve.
It shares microphysics and omits transport. The smooth test measures the
order on a populated trajectory. A star also needs fixed-grid timestep
refinement. In profiling builds use ``accepted_split_rank*.dat`` for the
accepted extrapolated exchanges. The ordinary source budget includes trials.

The external regression in ``test/configs/harry_hot_split.yaml`` runs
six steps of a compact 20 MeV star at spacing 0.25 and CFL 0.2. Follow
the instructions in ``test/check_hot_split.py`` to check the raw stages,
composition and integrated lepton numbers. For the extrapolated regression
change the stepper to ``imex_split2`` and use ``--z4 --split2``.

On the production Z4/WENOZ grid at code time 0.3 (about 1.48 microseconds),
the loss in mass-weighted muon fraction was 8.33e-5 for ``imex_split``
and 8.75e-5 for ``imex_split2``, both at CFL 0.2. The 48- and 96-step
first-order runs gave 8.80e-5 and 8.77e-5. Linear extrapolation gives
8.73e-5. ARS232 gave only 5.07e-5 at CFL 0.1 and failed at 0.2.
On a compact grid the ARS error changed sign and magnitude with refinement.
Replacing only the radiation spectrum used for the second opacity average
in a diagnostic build removed most of that discrepancy. A lagged grey
opacity can amplify errors in the predicted radiation mean even when both
lepton families are conserved.

The smooth source test measured orders 1.00 and 1.96 for the two split
methods. The stiff hot start did not show uniform second-order convergence.
The extrapolated method took about twice the wall time per full step in
this CPU example. Recheck convergence over the times, resolutions and
thermodynamic range of the intended application.

Harry charged-current grey averages always obtain the evolved fluid-frame
radiation mean energies, even when temperature_correction is false. That
switch controls the historical multiplicative prescription; Harry's provider
uses the radiation spectrum directly. Matter emissivity remains independent
of the radiation mean energy. Empty/floor-reset radiation retains the existing
matter-temperature fallback. Provider auto-selection is a configuration
default, not a statement that this treatment is validated for general BNS use.
