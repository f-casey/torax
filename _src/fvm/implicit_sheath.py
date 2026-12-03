# Copyright 2024 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Implicit sheath-limited inner BC for n_e, T_e, T_i (2026-12-03, flagged).

THE CONDITION (JG-PF Table 2 "sheath limited", Eqs. 156-157; ion sheath as Eq.
86). A limiter-connected layer of thickness delta_lim and connection length
L_par sits between the casing and the inner face. With uniform D, c_s and T
across it,
    lambda = sqrt(D L_par / c_s),   a = delta_lim / lambda,
    Gamma_par = -(D n / lambda) tanh(a/2),  Gamma_cas = -(D n / lambda)/sinh(a),
    Gamma = Gamma_par + Gamma_cas,
    q_s = T_s [gamma_s Gamma_par + (c_conv + chi_s/D) Gamma_cas],  s = e, i,
with c_s = sqrt((T_e + T_i)/m_i) and every quantity at the inner face. These
are local flux densities; the TOTAL through the face, which is what the solver
operator carries, is |g0_face[0]| times them: g0 = <|grad V|> is the area of
the flux surface (checked against the equilibrium contour, 2026-12-03).

D AND chi IN THE LAYER are the solver's own face-0 coefficients. TORAX's
particle flux d (dx/drho_mesh) with d = (g1/vpr) D_TORAX is the surface integral
of the local flux -D_perp |grad V| dn/dV for a D_perp uniform on the surface
(oint |grad V| dS = <|grad V|^2> = g1), so D_TORAX is the local D_perp:
D = d_face[n][0] / g1_over_vpr_face[0]. chi_s/D = d_face[T_s][0] /
(n_face keV_to_J d_face[n][0]), with the n_face the coefficients were built with
(TORAX's heat d_face carries n_face keV_to_J).

HOW IT IS IMPOSED. As in implicit_recycling.py: inside every residual
evaluation, after calc_coeffs, each channel's inner-face flux of TORAX's own
operator is an exact affine function of that channel's Dirichlet constraint,
F_k(b_k) = a0_k + b_k (a1_k - a0_k) (masked calc_c at b = 0 and 1). The three
conditions F_k(b) = target_k(b_n, b_Te, b_Ti) are a small nonlinear system
(c_s, lambda and the products n T); it is solved by Newton in log(b) with a
fixed iteration count, starting from the lagged face values, and the solved
constraints replace the Dirichlet values before the theta-method matrices are
built. The flux BC therefore REPLACES the operator's bracket at face 0 (the
pinch and enthalpy parts are inside the total), and jax differentiates through
the whole construction, so the outer Newton Jacobian includes the BC.

COEFFICIENTS SEE THE LAGGED FACE VALUES. The transport model reads face values,
so face-0 coefficients depend on the constraint. They are built from the face
values of the OLD state (newton_raphson_solve_block copies x_old's inner
constraints into core_profiles_t_plus_dt), and the solved constraints are
written back into the new state. At a stationary state lagged = solved, so the
converged state is exact; during transients face-0 coefficients lag one step.

NO CLIPPING, NO FLOOR. A failure shows up as a non-converged inner solve
(returned) or a non-finite residual.
"""
import dataclasses

import jax
import jax.numpy as jnp

from torax._src import constants
from torax._src.core_profiles import convertors
from torax._src.fvm import implicit_recycling

_SCALE = convertors.SCALING_FACTORS
_N_ITER = 40
_NAMES = ('n_e', 'T_e', 'T_i')


def _with_bcs(x, values: dict):
  """Copy of x with the left Dirichlet constraints of the named channels."""
  return tuple(
      dataclasses.replace(var, left_face_constraint=values[i])
      if i in values else var
      for i, var in enumerate(x)
  )


def layer_fluxes(pc, area, n_f, te_f, ti_f, d_n, d_e, d_i, g1ovpr0, n_coef):
  """Total sheath-limited fluxes through the inner face (physical units).

  Args: pc profile_conditions runtime params; area |g0_face[0]| (m^2); n_f
  (m^-3), te_f, ti_f (keV) face values; d_n, d_e, d_i the face-0 d_face of the
  n_e, T_e, T_i channels (d_i None if T_i is not evolving); g1ovpr0 geo.g1_over_vpr_face[0];
  n_coef the face density the coefficients were built with (m^-3).
  Returns (F_n [1/s], Q_e [W], Q_i [W], info dict); positive INTO the plasma
  (TORAX F = Cx + c sign), so all three are negative for a loss.
  """
  kev = constants.CONSTANTS.keV_to_J
  c_s = jnp.sqrt(kev * (te_f + ti_f) / pc.sheath_m_i)
  D = d_n / g1ovpr0
  lam = jnp.sqrt(D * pc.sheath_L_par / c_s)
  a = pc.sheath_delta_lim / lam
  v_par = (D / lam) * jnp.tanh(0.5 * a)
  # 1/sinh(a) without overflow (its derivative stays finite for large a)
  v_cas = (D / lam) * 2.0 * jnp.exp(-a) / (-jnp.expm1(-2.0 * a))
  chi_e_over_D = d_e / (n_coef * kev * d_n)
  w_e = pc.sheath_gamma_e * v_par + (pc.sheath_c_conv + chi_e_over_D) * v_cas
  F_n = -area * n_f * (v_par + v_cas)
  Q_e = -area * n_f * te_f * kev * w_e
  if d_i is None:
    Q_i, chi_i_over_D = jnp.zeros(()), jnp.zeros(())
  else:
    chi_i_over_D = d_i / (n_coef * kev * d_n)
    w_i = pc.sheath_gamma_i * v_par + (pc.sheath_c_conv + chi_i_over_D) * v_cas
    Q_i = -area * n_f * ti_f * kev * w_i
  info = dict(c_s=c_s, D_layer=D, lam=lam, a=a, v_par=v_par, v_cas=v_cas,
              chi_e_over_D=chi_e_over_D, chi_i_over_D=chi_i_over_D)
  return F_n, Q_e, Q_i, info


def solve_sheath_bc(x, coeffs, evolving_names, pc, geo, dirichlet_mode,
                    neumann_mode):
  """Inner constraints of n_e, T_e (, T_i) that satisfy the sheath condition.

  x: trial CellVariables (solver-scaled), carrying the LAGGED inner
  constraints the coefficients were built with. Returns (x_new, info).
  """
  for nm in ('n_e', 'T_e'):
    if nm not in evolving_names:
      raise ValueError(f'implicit_sheath_bc needs {nm} evolving; got '
                       f'{evolving_names}')
  idx = {nm: evolving_names.index(nm) for nm in _NAMES if nm in evolving_names}
  i_n, i_e = idx['n_e'], idx['T_e']
  i_i = idx.get('T_i')
  drho = geo.drho_norm
  chans = list(idx.values())
  zero = {i: jnp.zeros(()) for i in chans}
  one = {i: jnp.ones(()) for i in chans}
  a0 = implicit_recycling._inner_face_fluxes(
      _with_bcs(x, zero), coeffs, dirichlet_mode, neumann_mode, drho)
  a1 = implicit_recycling._inner_face_fluxes(
      _with_bcs(x, one), coeffs, dirichlet_mode, neumann_mode, drho)
  sl = a1 - a0
  area = jnp.abs(geo.g0_face[0])
  g1ovpr0 = geo.g1_over_vpr_face[0]
  d_n = coeffs.d_face[i_n][0]
  d_e = coeffs.d_face[i_e][0]
  d_i = None if i_i is None else coeffs.d_face[i_i][0]
  n_coef = x[i_n].left_face_constraint * _SCALE['n_e']   # lagged, as in coeffs

  def unpack(u):
    b = jnp.exp(u)
    te = b[1]
    ti = b[2] if i_i is not None else pc.sheath_Ti_over_Te * te
    return b, te, ti

  def resid(u):
    b, te, ti = unpack(u)
    n_f = b[0] * _SCALE['n_e']
    F_n, Q_e, Q_i, _ = layer_fluxes(pc, area, n_f, te, ti, d_n, d_e, d_i,
                                    g1ovpr0, n_coef)
    r = [(a0[i_n] + sl[i_n] * b[0]) * _SCALE['n_e'] / F_n - 1.0,
         (a0[i_e] + sl[i_e] * b[1]) * _SCALE['T_e'] / Q_e - 1.0]
    if i_i is not None:
      r.append((a0[i_i] + sl[i_i] * b[2]) * _SCALE['T_i'] / Q_i - 1.0)
    return jnp.stack(r)

  b_lag = [x[i_n].left_face_constraint, x[i_e].left_face_constraint]
  if i_i is not None:
    b_lag.append(x[i_i].left_face_constraint)
  u = jnp.log(jnp.stack(b_lag))

  def body(_, u):
    r = resid(u)
    J = jax.jacfwd(resid)(u)
    return u - jnp.linalg.solve(J, r)

  u = jax.lax.fori_loop(0, _N_ITER, body, u)
  b, te, ti = unpack(u)
  vals = {i_n: b[0], i_e: b[1]}
  if i_i is not None:
    vals[i_i] = b[2]
  F_n, Q_e, Q_i, info = layer_fluxes(pc, area, b[0] * _SCALE['n_e'], te, ti,
                                     d_n, d_e, d_i, g1ovpr0, n_coef)
  info.update(inner_residual=jnp.max(jnp.abs(resid(u))), F_n=F_n, Q_e=Q_e,
              Q_i=Q_i, n_face=b[0] * _SCALE['n_e'], T_e_face=te, T_i_face=ti)
  return _with_bcs(x, vals), info


LOG = []   # per-step info of the written-back solve (host side, diagnostic)


def record(info):
  """Append the write-back solve's info to LOG (jax.debug.callback)."""
  keys = tuple(sorted(info))
  jax.debug.callback(
      lambda *v: LOG.append({k: float(x) for k, x in zip(keys, v)}),
      *[info[k] for k in keys])


def lag_inner_constraints(core_profiles_t_plus_dt, x_old, evolving_names):
  """core_profiles_t_plus_dt with the inner constraints of the old state.

  x_old is solver-scaled; core_profiles are in physical units.
  """
  upd = {}
  for i, nm in enumerate(evolving_names):
    if nm in _NAMES:
      cv = getattr(core_profiles_t_plus_dt, nm)
      upd[nm] = dataclasses.replace(
          cv, left_face_constraint=x_old[i].left_face_constraint * _SCALE[nm])
  return dataclasses.replace(core_profiles_t_plus_dt, **upd)
