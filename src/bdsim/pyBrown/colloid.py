# pyBrown is a Brownian and Stokesian dynamics simulation tool
# Copyright (C) 2021  Tomasz Skora (tskora@ichf.edu.pl)
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see https://www.gnu.org/licenses.

"""Volume-integrated Lennard-Jones terms for two disjoint homogeneous balls.

The public callbacks live in pyBrown.interactions. Here a and b are the
material radii and r is the center distance, all in angstroms. Return
U'(r)/r alongside U so the two calculations can share their intermediates.
"""

import numpy as np


def _hamaker_bracket(x, y, ab):
    """Evaluate the Hamaker bracket even when the spheres are far apart."""
    # x = r² - (a+b)², y = x + 4ab. At long range the O(1/r²)
    # contributions cancel to leave O(1/r⁶). With t = 4ab/(x+y)
    # the bracket is 2[t/(1-t²) - atanh(t)]. Sum its odd series
    # for t <= 1/4, where the omitted relative tail is below 2e-16.
    t = 2.0 * ab / (x + 2.0 * ab)
    small = t <= 0.25
    result = np.empty_like(t)
    if small.any():
        z = t[small]
        z2 = z*z
        total = 0.0
        for k in range(14, 0, -1):
            total = 4*k/(2*k + 1) + z2*total
        result[small] = z*z2*total
    if not small.all():
        # Near contact t can round to 1. Keep the actual gap in x.
        w = 4.0 * ab[~small] / x[~small]
        result[~small] = 0.5*w + 2.0*ab[~small]/y[~small] - np.log1p(w)
    return result


# Coefficients of P_0 ... P_5 in the integrated r^-12 potential.
_REPULSION = (1., 23/10, 149/50, 167/75, 472/525, 16/105)


def _exact_repulsion(r, a, b, x, y, hamaker, sigma):
    """Evaluate Eq. 17 of Everaers & Ejtehadi without subtracting large terms.

    Apply the radial Laplacian three times to the integrated attraction:
    Δ³ r^-6 = 151200 r^-12. With u=(a+b)²/x, v=(a-b)²/y the result is
    the point-particle limit times (1+u)²(1+v)² sum_j c_j P_j.
    P_j is the coefficient of z^j in [(1-uz)(1-vz)]^-2. Differentiating
    that generating function gives the recurrence below. Its radial
    derivative, including the prefactor, gives the force in the same pass.
    """
    u = (a+b)**2 / x
    v = (a-b)**2 / y
    scale = (16./9.) * hamaker * (a*b / r**2)**3 * (sigma/r)**6
    scale *= ((1.0+u)*(1.0+v))**2
    total, product = u+v, u*v
    prev, current = 0., 1.
    energy = slope = 0.
    for j, c in enumerate(_REPULSION):
        following = ((j+2)*total*current - (j+3)*product*prev) / (j+1)
        energy += c * current
        slope += c * ((6+j)*current + (j+1)*following)
        prev, current = current, following
    return -2.0*scale*slope/r**2, scale*energy


def sphere_terms(r, a, b, model):
    """Return U'(r)/r and U for arrays of valid pairs before cutoff handling.

    The attraction is exact. The leading repulsion is the small-gap
    limit of the volume integral (Everaers & Ejtehadi, Eqs. 16–19).
    Never regularize the divergence by silently clipping h.
    """
    s = a + b
    h = r - s
    if np.any(h <= 0):
        raise ValueError("colloid requires a positive surface gap r - (R_i + R_j) > 0")
    ab = a*b
    x = h*(r+s)
    y = x + 4.0*ab
    hamaker = model["hamaker"]
    repulsion = model["repulsion"]
    if repulsion == "exact":
        coeff, energy = _exact_repulsion(r, a, b, x, y, hamaker, model["sigma"])
    elif repulsion == "leading":
        energy = (hamaker/1260.) * (ab/s) * (model["sigma"]/h)**6 / h
        coeff = -7.0*energy / (r*h)
    else:
        coeff = energy = 0.
    if model["attraction"]:
        energy = energy - (hamaker/6.) * _hamaker_bracket(x, y, ab)
        coeff = coeff + (hamaker/6.) * (4.0*ab)**3 / (x*y)**2
    if not (np.all(np.isfinite(energy)) and np.all(np.isfinite(coeff))):
        raise ValueError("Nonfinite colloid energy or force. Check the gap and parameter scales.")
    return coeff, energy
