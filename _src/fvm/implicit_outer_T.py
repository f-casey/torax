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

"""Implicit outer-face (rho = 1) T_e, T_i boundary conditions (2026-12-15, flagged).

profile_conditions.outer_T_bc (static):
  'dirichlet'  T_e, T_i right constraints as configured (default; this module is
               never called, exact no-op).
  'zero_grad'  zero T gradient at the outer face: b_s = x_s[N-1] (TORAX's right-face
               gradient is (b - x[N-1])/(drho/2)).
  'marginal'   the QL model's own edge-face d_U equals gamma. The model forms
               d_U = -(U/p) jnp.gradient(p, rho_hat_face)/(dU/drho_hat) with
               p = n_face (T_e,face + T_i,face); at the last face jnp.gradient is
               the one-sided difference, so d_U(N) = gamma <=> p_N = p_{N-1}/K,
               K = 1 + gamma (rho_hat_N - rho_hat_{N-1}) dU_N/U_N
               (profile_conditions.outer_marginal_K, built by the caller from the
               model's U_face, dU_drho_face, rho_hat_face). Imposed per species:
               b_s = n_{N-1} T_s,{N-1}/(n_b K), face N-1 values = mean of cells N-2,
               N-1 (TORAX interior faces), n_b = the n_e right constraint. The sum
               then gives p_N = p_{N-1}/K exactly. A Robin condition on T given n.
  'sheath'     sheath/limiter heat flux through the outer face with the coil's
               machinery (implicit_sheath.layer_fluxes: same gamma_e, gamma_i,
               L_par, delta_lim, c_conv, m_i), outer-face quantities: area
               |g0_face[-1]|, D = d_face[n][-1]/g1_over_vpr_face[-1], chi_s/D from
               d_face[T_s][-1], n_f = the n_e right constraint (n stays Dirichlet;
               only the T channels are re-solved). The operator's outer-face heat
               flux of each channel is affine in its constraint, F(b) = a0 + b (a1 -
               a0); F(b) = Q_s(b_e, b_i) is solved by Newton in log b (40 fixed
               iterations), as in implicit_sheath.

HOW IT IS IMPOSED (as implicit_sheath): inside every residual evaluation, after
calc_coeffs, the right constraints of T_e (, T_i) are recomputed from the trial
state and replace the configured Dirichlet values before the theta-method
matrices are built; jax differentiates through, so the Newton Jacobian includes
the BC. Transport coefficients see the LAGGED right constraints (the old state's,
copied into core_profiles_t_plus_dt by newton_raphson_solve_block); the solved
values are written back into the new state. At a stationary state lagged = solved.
NO CLIPPING, NO FLOOR.
"""
import dataclasses

import jax
import jax.numpy as jnp

from torax._src import constants
from torax._src.core_profiles import convertors
from torax._src.fvm import discrete_system
from torax._src.fvm import implicit_sheath

_SCALE = convertors.SCALING_FACTORS
_N_ITER = 40
_T_NAMES = ('T_e', 'T_i')
MODES = ('dirichlet', 'zero_grad', 'marginal', 'sheath')


def _with_right_bcs(x, values: dict):
  return tuple(
      dataclasses.replace(var, right_face_constraint=values[i])
      if i in values else var
      for i, var in enumerate(x)
  )


def _peclet_to_alpha(p):
  """convection_terms.make_convection_terms' Peclet weighting (verbatim copy)."""
  eps = 1e-3
  p = jnp.where(jnp.abs(p) < eps, eps, p)
  alpha_pg10 = (p - 1) / p
  alpha_p0to10 = ((p - 1) + (1 - p / 10) ** 5) / p
  alpha_pneg10to0 = ((1 + p / 10) ** 5 - 1) / p
  alpha_plneg10 = -1 / p
  alpha = 0.5 * jnp.ones_like(p)
  alpha = jnp.where(p > 10.0, alpha_pg10, alpha)
  alpha = jnp.where(jnp.logical_and(10.0 >= p, p > eps), alpha_p0to10, alpha)
  alpha = jnp.where(jnp.logical_and(-eps > p, p >= -10), alpha_pneg10to0, alpha)
  alpha = jnp.where(p < -10.0, alpha_plneg10, alpha)
  return alpha


def _outer_face_fluxes(x, coeffs, dirichlet_mode, neumann_mode, drho):
  """Per-channel flux through the OUTER face from TORAX's own operator, in each
  channel's solver-scaled units; positive adds to the domain (F = Cx + c).

  Closed form of the last row of calc_c with d_face, v_face masked to the outer
  face (every other row is then identically zero): the right-Dirichlet rows of
  diffusion_terms.make_diffusion_terms and convection_terms.make_convection_terms
  (distance to the right ghost centre = last cell width w). Replaces the dense
  calc_c build (2026-12-16): under the dense JAC_ONLY jacfwd (900 tangents) the
  dense C carried a 900^3 tangent and ran out of memory. Checked equal to the
  dense masked calc_c version to rounding (all three dirichlet modes).
  """
  del neumann_mode   # the right face is always a value constraint here
  dr = jnp.atleast_1d(drho)[-1]
  out = []
  for i, var in enumerate(x):
    w = var.cell_widths[-1]
    b = var.right_face_constraint
    xl = var.value[-1]
    d = coeffs.d_face[i][-1]
    f = 2.0 * d * (b - xl) / (w * w)                     # diffusion, Dirichlet row
    if coeffs.v_face is not None:
      v = coeffs.v_face[i][-1]
      dc = jnp.where(d < 0.0, -1.0, 1.0) * jnp.maximum(1e-20, jnp.abs(d))
      a = _peclet_to_alpha(0.5 * w * v / dc)
      if dirichlet_mode == 'ghost':
        f = f + (v * (1.0 - 2.0 * a) * xl - 2.0 * v * (1.0 - a) * b) / w
      elif dirichlet_mode == 'direct':
        f = f - v * b / w
      elif dirichlet_mode == 'semi-implicit':
        f = f + (-a * v * xl - v * (1.0 - a) * b) / w
      else:
        raise ValueError(dirichlet_mode)
    out.append(f * dr)
  return jnp.stack(out)


def solve_outer_T_bc(x, coeffs, evolving_names, pc, geo, dirichlet_mode,
                     neumann_mode):
  """Right constraints of T_e (, T_i) for pc.outer_T_bc. Returns (x_new, info)."""
  mode = pc.outer_T_bc
  if mode not in MODES[1:]:
    raise ValueError(f'outer_T_bc {mode!r}')
  idx = {nm: evolving_names.index(nm) for nm in _T_NAMES if nm in evolving_names}
  if 'T_e' not in idx:
    raise ValueError('outer_T_bc needs T_e evolving')
  if mode in ('marginal', 'sheath') and 'n_e' not in evolving_names:
    raise ValueError(f'outer_T_bc {mode!r} needs n_e evolving')
  i_n = evolving_names.index('n_e') if 'n_e' in evolving_names else None
  i_e, i_i = idx['T_e'], idx.get('T_i')
  chans = list(idx.values())
  info = {}
  if mode == 'zero_grad':
    vals = {i: x[i].value[-1] for i in chans}
  elif mode == 'marginal':
    n = x[i_n].value
    n_nm1 = 0.5 * (n[-2] + n[-1])
    n_b = x[i_n].right_face_constraint
    vals = {i: n_nm1 * 0.5 * (x[i].value[-2] + x[i].value[-1])
               / (n_b * pc.outer_marginal_K) for i in chans}
  else:  # sheath
    zero = {i: jnp.zeros(()) for i in chans}
    one = {i: jnp.ones(()) for i in chans}
    drho = geo.drho_norm
    a0 = _outer_face_fluxes(_with_right_bcs(x, zero), coeffs, dirichlet_mode,
                            neumann_mode, drho)
    a1 = _outer_face_fluxes(_with_right_bcs(x, one), coeffs, dirichlet_mode,
                            neumann_mode, drho)
    sl = a1 - a0
    area = jnp.abs(geo.g0_face[-1])
    g1ovpr = geo.g1_over_vpr_face[-1]
    d_n = coeffs.d_face[i_n][-1]
    d_e = coeffs.d_face[i_e][-1]
    d_i = None if i_i is None else coeffs.d_face[i_i][-1]
    n_f = x[i_n].right_face_constraint * _SCALE['n_e']
    n_coef = n_f      # n is Dirichlet at the outer face: lagged = current

    def unpack(u):
      b = jnp.exp(u)
      te = b[0]
      ti = b[1] if i_i is not None else pc.sheath_Ti_over_Te * te
      return b, te, ti

    def resid(u):
      b, te, ti = unpack(u)
      _, Q_e, Q_i, _ = implicit_sheath.layer_fluxes(
          pc, area, n_f, te, ti, d_n, d_e, d_i, g1ovpr, n_coef)
      r = [(a0[i_e] + sl[i_e] * b[0]) * _SCALE['T_e'] / Q_e - 1.0]
      if i_i is not None:
        r.append((a0[i_i] + sl[i_i] * b[1]) * _SCALE['T_i'] / Q_i - 1.0)
      return jnp.stack(r)

    b_lag = [x[i_e].right_face_constraint]
    if i_i is not None:
      b_lag.append(x[i_i].right_face_constraint)
    u = jnp.log(jnp.stack(b_lag))

    def body(_, u):
      return u - jnp.linalg.solve(jax.jacfwd(resid)(u), resid(u))

    u = jax.lax.fori_loop(0, _N_ITER, body, u)
    b, te, ti = unpack(u)
    vals = {i_e: b[0]}
    if i_i is not None:
      vals[i_i] = b[1]
    _, Q_e, Q_i, info = implicit_sheath.layer_fluxes(
        pc, area, n_f, te, ti, d_n, d_e, d_i, g1ovpr, n_coef)
    info.update(inner_residual=jnp.max(jnp.abs(resid(u))), Q_e=Q_e, Q_i=Q_i,
                area=area)
  info.update(T_e_face=vals[i_e] * _SCALE['T_e'],
              T_i_face=(vals[i_i] * _SCALE['T_i'] if i_i is not None
                        else jnp.zeros(())))
  return _with_right_bcs(x, vals), info


LOG = []   # per-step info of the written-back solve (host side, diagnostic)


def record(info):
  keys = tuple(sorted(info))
  jax.debug.callback(
      lambda *v: LOG.append({k: float(x) for k, x in zip(keys, v)}),
      *[info[k] for k in keys])


def lag_outer_constraints(core_profiles_t_plus_dt, x_old, evolving_names):
  """core_profiles_t_plus_dt with the T right constraints of the old state."""
  upd = {}
  for i, nm in enumerate(evolving_names):
    if nm in _T_NAMES:
      cv = getattr(core_profiles_t_plus_dt, nm)
      upd[nm] = dataclasses.replace(
          cv, right_face_constraint=x_old[i].right_face_constraint * _SCALE[nm])
  return dataclasses.replace(core_profiles_t_plus_dt, **upd)
