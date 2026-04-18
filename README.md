# High-Harmonic Generation — Semi-Classical Three-Step Model

A Python simulation of High-Harmonic Generation (HHG) using the semi-classical
three-step model, implemented in atomic units with ionisation-rate weighting.

Reproduces the celebrated HHG cutoff law to within **0.04 eV** of the theoretical value:

$$E_{\text{cutoff}} = I_p + 3.17 \, U_p$$

---

## Background

When an intense laser pulse (intensity ~10¹⁴ W/cm²) interacts with an atom,
three things happen in rapid succession — the *three steps*:

1. **Ionisation** — The laser field temporarily overpowers the atomic potential.
   The electron tunnels out near the peak of the field, born at position *x* = 0
   with zero initial velocity.

2. **Propagation** — The freed electron is accelerated by the oscillating laser
   field. Its trajectory is governed by classical Newtonian mechanics:

$$\ddot{x}(t) = -E(t) = -E_0 \sin(\omega t)$$

3. **Recollision** — When the laser field reverses direction, the electron is
   driven back toward the parent ion. On recombination, it releases the energy
   stored in its motion as a high-energy photon (a *high harmonic*).

The maximum photon energy — the **cutoff** — is set entirely by two quantities:

| Symbol | Name | Physical meaning |
|--------|------|-----------------|
| $I_p$ | Ionisation potential | Energy cost of removing the electron |
| $U_p = E_0^2 / 4\omega^2$ | Ponderomotive energy | Average kinetic energy of a free electron oscillating in the laser field |

This model is *semi-classical*: ionisation (Step 1) is treated quantum
mechanically via tunnel ionisation rates; propagation and recollision
(Steps 2–3) use classical mechanics. It was first introduced by
Corkum (1993) and Kulander et al. (1993), and underpins the entire
field of attosecond science.

---

## Simulation

The script scans **3,000 electron birth times** across one optical half-cycle,
solves the classical equations of motion for each trajectory, and records the
return kinetic energy at recollision. Trajectories are weighted by a
simplified ADK tunnel-ionisation rate:

$$w(t_0) \propto \exp\!\left( -\frac{2(2I_p)^{3/2}}{3|E(t_0)|} \right)$$

### Parameters

| Parameter | Value |
|-----------|-------|
| Laser wavelength | 800 nm (Ti:Sapphire) |
| Laser intensity | 2 × 10¹⁴ W/cm² |
| Target atom | Hydrogen (*I*_p = 13.6 eV) |
| All calculations | Atomic units (ℏ = *m*_e = *e* = 1) |

### Result

| Quantity | Value |
|----------|-------|
| Theoretical cutoff $I_p + 3.17U_p$ | 51.44 eV |
| Simulated maximum photon energy | 51.48 eV |
| Agreement | **0.04 eV** |

---

## Output

Running the script produces a four-panel figure:

![HHG Simulation Output](hhg_three_step_model.png)

| Panel | Contents |
|-------|----------|
| Top-left | Laser electric field *E*(*t*) — the driving force |
| Top-right | Classical electron trajectories *x*(*t*) for representative birth times |
| Bottom-left | Return photon energy vs. electron birth phase — showing the cutoff ceiling |
| Bottom-right | Weighted HHG photon energy spectrum with annotated cutoff |

---

## Requirements

```
numpy
matplotlib
```

Install with:

```bash
pip install numpy matplotlib
```

---

## Usage

```bash
python hhg_simulation.py
```

The script prints simulation parameters and key results to the terminal,
and saves `hhg_three_step_model.png` in the working directory.

---

## Connection to Attosecond Science

The cutoff law $E_\text{cutoff} = I_p + 3.17 U_p$ is one of the most important
results in strong-field physics. It arises purely from classical mechanics in a
sinusoidal field — the factor 3.17 is exact, not fitted.

In the full quantum treatment (the Strong Field Approximation, or SFA), the
same cutoff appears as a consequence of saddle-point methods applied to
highly-oscillatory time integrals — the same integrals that
**Picard–Lefschetz theory** evaluates by deforming integration contours into
complex space. The classical trajectories computed here correspond directly to
the **quantum orbits** (saddle points) that emerge from that mathematical
framework.

This simulation therefore sits at the classical foundation of attosecond
physics: it is the reference model against which quantum simulations
(e.g. TDSE solvers such as Qprop and SCID) are always benchmarked.

---

## References

- P. B. Corkum, *Plasma perspective on strong-field multiphoton ionisation*,
  **PRL 71**, 1994 (1993)
- K. C. Kulander et al., *Dynamics of short-pulse excitation, ionization and
  harmonic conversion* (1993)
- D. M. Villeneuve, *Attosecond Science*, **Contemporary Physics 59**, 47 (2018)
- M. Khokhlova, E. Pisanty, A. Zaïr, *Shining the shortest flashes of light on
  the secret life of electrons*, **Adv. Photonics 5**, 060501 (2023)
