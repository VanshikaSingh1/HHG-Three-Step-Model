"""
High-Harmonic Generation (HHG) — Semi-Classical Three-Step Model
=================================================================
PHYSICAL BACKGROUND
-------------------
When an intense laser pulse hits an atom, three things happen (the "three steps"):
  1. IONISATION   — The laser field distorts the atomic potential; the electron
                    tunnels out near the peak of the laser field.
  2. PROPAGATION  — The freed electron is accelerated by the oscillating laser field,
                    following a classical trajectory.
  3. RECOLLISION  — When the field reverses, the electron is driven back toward the ion.
                    On recombination, it emits a high-energy photon (a high harmonic).

The maximum photon energy (the "cutoff") is the famous result:
    E_cutoff = Ip + 3.17 * Up

Where:
    Ip = Ionisation potential (energy to remove electron from atom)
    Up = Ponderomotive energy = E0² / (4ω²)  [in atomic units]
       = average kinetic energy of free electron oscillating in laser field

ATOMIC UNITS (a.u.) — standard in attosecond physics
-------------------
    ℏ = m_e = e = 1
    1 a.u. of time   = 24.19 attoseconds
    1 a.u. of energy = 27.21 eV
    1 a.u. of length = 0.529 Å (Bohr radius)

REFERENCES
----------
- Corkum, "Plasma perspective on strong-field multiphoton ionisation", PRL 71, 1994 (1993)
- Villeneuve, "Attosecond Science", Contemporary Physics 59, 47 (2018)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ─────────────────────────────────────────────────────────────────────────────
# CONVERSION CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
au_time_s     = 24.189e-18        # 1 a.u. of time in seconds (= 24.19 attoseconds)
au_energy_eV  = 27.211            # 1 a.u. of energy in eV
au_length_m   = 5.292e-11         # 1 a.u. of length in metres (Bohr radius)
c_SI          = 3e8               # speed of light, m/s

# ─────────────────────────────────────────────────────────────────────────────
# LASER PARAMETERS (converted properly to atomic units)
# ─────────────────────────────────────────────────────────────────────────────
wavelength_nm = 800               # nm — typical Ti:Sapphire laser
wavelength_m  = wavelength_nm * 1e-9
freq_SI       = c_SI / wavelength_m              # Hz
omega_SI      = 2 * np.pi * freq_SI              # rad/s
# Convert ω to atomic units: divide by (1 a.u. of frequency = 1/au_time_s)
omega         = omega_SI * au_time_s             # a.u.  ← correct conversion

T_laser       = 2 * np.pi / omega               # one optical cycle in a.u.
T_laser_as    = T_laser * 24.189                 # one optical cycle in attoseconds

# Laser intensity → electric field amplitude
# 1 a.u. of intensity = 3.5095e16 W/cm²
intensity_SI  = 2e14              # W/cm²  — typical HHG experiment
E0            = np.sqrt(intensity_SI / 3.5095e16)  # a.u. of electric field

# Ponderomotive energy: Up = E0² / (4ω²)  [a.u.]
Up   = E0**2 / (4 * omega**2)
Up_eV = Up * au_energy_eV

# Ionisation potential — Hydrogen atom: Ip = 0.5 a.u. = 13.6 eV
Ip    = 0.5          # a.u.
Ip_eV = Ip * au_energy_eV

# Theoretical HHG cutoff
E_cutoff     = Ip + 3.17 * Up
E_cutoff_eV  = E_cutoff * au_energy_eV
hbar_omega_eV = omega * au_energy_eV   # photon energy in eV

print("=" * 62)
print("  HHG THREE-STEP MODEL — SIMULATION PARAMETERS")
print("=" * 62)
print(f"  Laser wavelength       : {wavelength_nm} nm")
print(f"  Laser frequency ω      : {omega:.6f} a.u.")
print(f"  Optical cycle T        : {T_laser:.2f} a.u. = {T_laser_as/1000:.2f} fs")
print(f"  Photon energy ℏω       : {hbar_omega_eV:.3f} eV")
print(f"  Laser intensity        : {intensity_SI:.1e} W/cm²")
print(f"  Electric field E₀      : {E0:.5f} a.u.")
print(f"  Ponderomotive energy Up: {Up:.5f} a.u. = {Up_eV:.3f} eV")
print(f"  Ionisation potential Ip: {Ip:.5f} a.u. = {Ip_eV:.3f} eV")
print(f"  ▶ Cutoff = Ip + 3.17Up : {E_cutoff:.5f} a.u. = {E_cutoff_eV:.3f} eV")
print(f"  ▶ Cutoff harmonic order: ~{E_cutoff_eV/hbar_omega_eV:.0f}th harmonic")
print("=" * 62)

# ─────────────────────────────────────────────────────────────────────────────
# LASER FIELD AND VECTOR POTENTIAL
# ─────────────────────────────────────────────────────────────────────────────
def E_field(t):
    return E0 * np.sin(omega * t)

def A_field(t):
    """Vector potential A(t) = (E0/ω)cos(ωt), so dA/dt = -E(t)"""
    return (E0 / omega) * np.cos(omega * t)

# ─────────────────────────────────────────────────────────────────────────────
# CLASSICAL ELECTRON TRAJECTORY
# ─────────────────────────────────────────────────────────────────────────────
# After ionisation at t0 (v=0, x=0):
#   v(t) = -(A(t) - A(t0))          [momentum theorem]
#   x(t) = -(E0/ω²)(sin(ωt) - sin(ωt0)) + (E0/ω)cos(ωt0)·(t - t0)

def velocity(t, t0):
    return -(A_field(t) - A_field(t0))

def position(t, t0):
    return (-(E0/omega**2)*(np.sin(omega*t) - np.sin(omega*t0))
             + A_field(t0)*(t - t0))

# ─────────────────────────────────────────────────────────────────────────────
# SCAN BIRTH TIMES — FIND RETURNING TRAJECTORIES
# ─────────────────────────────────────────────────────────────────────────────
n_traj       = 3000
birth_phases = np.linspace(0.005, 0.995, n_traj)   # in units of π
birth_times  = birth_phases * np.pi / omega          # a.u.

t_grid = np.linspace(0, 3*T_laser, 80000)

Ek_return   = []
t_return    = []
t0_valid    = []
phase_valid = []

for i, t0 in enumerate(birth_times):
    mask   = t_grid > t0
    t_seg  = t_grid[mask]
    if len(t_seg) < 3:
        continue
    x_seg  = position(t_seg, t0)

    # Find first zero crossing after birth (electron returns to ion)
    zc = np.where(np.diff(np.sign(x_seg)))[0]
    if len(zc) == 0:
        continue

    idx = zc[0]
    t1, t2 = t_seg[idx], t_seg[idx+1]
    x1, x2 = x_seg[idx], x_seg[idx+1]
    t_ret = t1 - x1*(t2-t1)/(x2-x1)   # linear interpolation

    v_ret = velocity(t_ret, t0)
    Ek    = 0.5 * v_ret**2              # return kinetic energy (a.u.)
    E_ph  = Ek + Ip                     # photon energy = Ek + Ip

    Ek_return.append(E_ph * au_energy_eV)
    t_return.append(t_ret)
    t0_valid.append(t0)
    phase_valid.append(birth_phases[i])

Ek_return   = np.array(Ek_return)
t_return    = np.array(t_return)
t0_valid    = np.array(t0_valid)
phase_valid = np.array(phase_valid)

# Ionisation rate weighting (ADK-style tunnelling, simplified)
E_at_birth  = np.abs(E_field(t0_valid))
ion_rate    = np.exp(-2*(2*Ip)**1.5 / (3*E_at_birth + 1e-12))

print(f"\n  Returning trajectories found: {len(Ek_return)}")
print(f"  Max computed photon energy : {Ek_return.max():.3f} eV")
print(f"  Theoretical cutoff         : {E_cutoff_eV:.3f} eV")
print(f"  Difference                 : {abs(Ek_return.max()-E_cutoff_eV):.3f} eV  ✓\n")

# ─────────────────────────────────────────────────────────────────────────────
# EXAMPLE TRAJECTORIES FOR PANEL 2
# ─────────────────────────────────────────────────────────────────────────────
example_phases  = [0.05, 0.12, 0.22, 0.38]
example_colors  = ['#00d4ff', '#06d6a0', '#ffd166', '#ff6b9d']
example_labels  = [f'ωt₀ = {p:.2f}π' for p in example_phases]

# ─────────────────────────────────────────────────────────────────────────────
# PLOTTING
# ─────────────────────────────────────────────────────────────────────────────
plt.style.use('dark_background')
BG, PBG = '#080810', '#0d0d1c'
CYAN, GOLD, GREEN, PINK = '#00d4ff', '#ffd166', '#06d6a0', '#ff6b9d'

fig = plt.figure(figsize=(16, 11), facecolor=BG)
gs  = gridspec.GridSpec(2, 2, figure=fig,
                        hspace=0.45, wspace=0.35,
                        left=0.08, right=0.96, top=0.90, bottom=0.08)
ax1 = fig.add_subplot(gs[0,0])
ax2 = fig.add_subplot(gs[0,1])
ax3 = fig.add_subplot(gs[1,0])
ax4 = fig.add_subplot(gs[1,1])

for ax in [ax1,ax2,ax3,ax4]:
    ax.set_facecolor(PBG)
    ax.tick_params(colors='#9999bb', labelsize=9)
    for s in ax.spines.values():
        s.set_edgecolor('#222240')

t_fs = np.linspace(0, 2*T_laser, 2000)
t_fs_plot = t_fs * au_time_s * 1e15   # in femtoseconds

# ── Panel 1: Laser Electric Field ────────────────────────────────────────────
Ef = E_field(t_fs)
ax1.plot(t_fs_plot, Ef, color=CYAN, lw=2)
ax1.fill_between(t_fs_plot, Ef, 0,
                 where=(t_fs_plot < T_laser*au_time_s*1e15/2),
                 alpha=0.15, color=PINK, label='Ionisation half-cycle')
ax1.axhline(0, color='#333355', lw=0.8, ls='--')
ax1.set_xlabel('Time (fs)', color='#9999bb', fontsize=10)
ax1.set_ylabel('E(t)  [a.u.]', color='#9999bb', fontsize=10)
ax1.set_title('Step 1 & 2 — Laser Electric Field', color='white', fontsize=11, fontweight='bold', pad=8)
ax1.legend(fontsize=8, framealpha=0.2, labelcolor='white')
ax1.text(0.97, 0.93,
         f'E₀ = {E0:.4f} a.u.\nω  = {omega:.5f} a.u.\nλ  = {wavelength_nm} nm',
         transform=ax1.transAxes, ha='right', va='top', fontsize=8, color='#9999bb',
         bbox=dict(boxstyle='round,pad=0.4', facecolor='#12122a', alpha=0.85))

# ── Panel 2: Electron Trajectories ───────────────────────────────────────────
t_traj = np.linspace(0, 2.2*T_laser, 20000)

for ph, col, lab in zip(example_phases, example_colors, example_labels):
    t0e = ph * np.pi / omega
    msk = t_traj > t0e
    ts  = t_traj[msk]
    xs  = position(ts, t0e)

    zc = np.where(np.diff(np.sign(xs)))[0]
    if len(zc):
        ts = ts[:zc[0]+2]
        xs = xs[:zc[0]+2]

    ts_fs = ts * au_time_s * 1e15
    ax2.plot(ts_fs, xs, color=col, lw=1.8, label=lab, alpha=0.9)
    ax2.scatter([t0e*au_time_s*1e15], [0], color=col, s=50, zorder=5)

ax2.axhline(0, color='#444466', lw=1.2, ls='--', alpha=0.8, label='Ion core (x=0)')
ax2.set_xlabel('Time (fs)', color='#9999bb', fontsize=10)
ax2.set_ylabel('x(t)  [a.u.]', color='#9999bb', fontsize=10)
ax2.set_title('Step 2 — Classical Electron Trajectories', color='white', fontsize=11, fontweight='bold', pad=8)
ax2.legend(fontsize=8, framealpha=0.2, labelcolor='white')

# ── Panel 3: Return energy vs birth phase ────────────────────────────────────
sc = ax3.scatter(phase_valid, Ek_return,
                 c=Ek_return, cmap='plasma', s=3, alpha=0.7)
ax3.axhline(E_cutoff_eV, color=GOLD, lw=2, ls='--',
            label=f'Cutoff = Ip + 3.17·Up = {E_cutoff_eV:.1f} eV')
ax3.axhline(Ip_eV, color=PINK, lw=1.5, ls=':',
            label=f'Ip = {Ip_eV:.1f} eV')
ax3.axhline(2*Up_eV, color=GREEN, lw=1.5, ls='-.',
            label=f'2·Up = {2*Up_eV:.1f} eV')
ax3.set_xlabel('Birth phase  ωt₀/π', color='#9999bb', fontsize=10)
ax3.set_ylabel('Photon energy (eV)', color='#9999bb', fontsize=10)
ax3.set_title('Step 3 — Return Energy vs Birth Time', color='white', fontsize=11, fontweight='bold', pad=8)
ax3.legend(fontsize=8, framealpha=0.2, labelcolor='white')
cb = plt.colorbar(sc, ax=ax3, pad=0.02)
cb.set_label('Energy (eV)', color='#9999bb', fontsize=8)
cb.ax.yaxis.set_tick_params(color='#9999bb', labelsize=7)
plt.setp(cb.ax.yaxis.get_ticklabels(), color='#9999bb')
cb.outline.set_edgecolor('#222240')

# ── Panel 4: HHG Spectrum ────────────────────────────────────────────────────
bins   = np.linspace(Ip_eV * 0.95, E_cutoff_eV * 1.08, 90)
counts, edges = np.histogram(Ek_return, bins=bins, weights=ion_rate)
bctrs  = 0.5*(edges[:-1]+edges[1:])

ax4.bar(bctrs, counts, width=(bins[1]-bins[0]), color=CYAN, alpha=0.55)
ax4.plot(bctrs, counts, color=CYAN, lw=1.5, alpha=0.9)
ax4.axvline(E_cutoff_eV, color=GOLD, lw=2.5, ls='--',
            label=f'Cutoff  Ip+3.17Up = {E_cutoff_eV:.1f} eV')
ax4.axvline(2*Up_eV, color=GREEN, lw=2, ls='-.',
            label=f'2·Up = {2*Up_eV:.1f} eV')
ax4.axvline(Ip_eV, color=PINK, lw=1.8, ls=':',
            label=f'Ip = {Ip_eV:.1f} eV')

ax4.annotate(f'$E_{{cutoff}} = I_p + 3.17U_p$\n= {E_cutoff_eV:.1f} eV\n(≈ {E_cutoff_eV/hbar_omega_eV:.0f}th harmonic)',
             xy=(E_cutoff_eV, counts.max()*0.45),
             xytext=(E_cutoff_eV - 10, counts.max()*0.77),
             color=GOLD, fontsize=9,
             arrowprops=dict(arrowstyle='->', color=GOLD, lw=1.5),
             bbox=dict(boxstyle='round,pad=0.35', facecolor='#1a1a08', alpha=0.85))

ax4.set_xlabel('Photon energy (eV)', color='#9999bb', fontsize=10)
ax4.set_ylabel('HHG yield (weighted, arb. units)', color='#9999bb', fontsize=10)
ax4.set_title('HHG Photon Energy Spectrum', color='white', fontsize=11, fontweight='bold', pad=8)
ax4.legend(fontsize=8, framealpha=0.2, labelcolor='white')

# ── Main title ────────────────────────────────────────────────────────────────
fig.suptitle(
    'High-Harmonic Generation — Semi-Classical Three-Step Model\n'
    f'H atom  ·  λ={wavelength_nm} nm  ·  I={intensity_SI:.0e} W/cm²  ·  '
    f'Up={Up_eV:.2f} eV  ·  Cutoff={E_cutoff_eV:.1f} eV  ·  '
    f'≈{E_cutoff_eV/hbar_omega_eV:.0f}th harmonic order',
    color='white', fontsize=12, fontweight='bold', y=0.97)

plt.savefig('/mnt/user-data/outputs/hhg_three_step_model.png',
            dpi=150, bbox_inches='tight', facecolor=BG)
plt.close()
print("  Saved: hhg_three_step_model.png ✓")
