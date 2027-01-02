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


"""Periodic candidate pairs for short-range potentials and hard spheres.

The physical cutoff remains in :mod:`pyBrown.interactions`. A Verlet list
only limits the pairs presented to the same energy and force kernels.
Hard spheres have an independent list built from hydrodynamic radii.
Both the full and buffered searches use the same native contact tests.
See :ref:`verlet` for the input setting and rebuild criterion.
"""

import ctypes
import math
import numpy as np

from pyBrown.bead import lib, _double_input, _double_output, _int_input


_int_output = np.ctypeslib.ndpointer(dtype=np.intc, flags=('C_CONTIGUOUS', 'ALIGNED', 'WRITEABLE'))
_build = getattr(lib, "build_verlet_pairs", None)
_vectors = getattr(lib, "verlet_vectors", None)
if _build is not None and _vectors is not None:
    _build.argtypes = [_double_input, _double_input, ctypes.c_int, ctypes.c_int,
                       ctypes.c_double, ctypes.c_double, ctypes.c_int, _int_output,
                       _int_output, ctypes.c_size_t]
    _build.restype = ctypes.c_size_t
    _vectors.argtypes = [_double_input, _int_input, ctypes.c_size_t, ctypes.c_int,
                         ctypes.c_double, _double_output]
    _vectors.restype = None


_overlaps = getattr(lib, "check_verlet_overlaps", None)
_contact = getattr(lib, "first_verlet_contact", None)
if _overlaps is not None and _contact is not None:
    _buffer_args = [_int_input, ctypes.c_size_t, _double_input, _double_input, ctypes.c_double]
    _overlaps.argtypes = lib.check_overlaps.argtypes + _buffer_args
    _overlaps.restype = ctypes.c_int
    _contact.argtypes = lib.first_sphere_contact.argtypes + _buffer_args
    _contact.restype = ctypes.c_int


class _PeriodicPairs:
    """Share the linked-cell builder and reference geometry between searches."""

    def __init__(self, box_length, skin):
        if _build is None or _vectors is None:
            raise RuntimeError("Rebuild and reinstall libpyBrown to enable verlet_skin")
        if not math.isfinite(box_length) or box_length <= 0 or not math.isfinite(skin) or skin <= 0:
            raise ValueError("Verlet lists require positive finite box_length and verlet_skin")
        self.box_length = float(box_length)
        self.skin = float(skin)
        self.rebuilds = self.pair_count = 0
        self._reference = None

    def __reduce__(self):
        """Keep scratch arrays and derived indices out of checkpoints."""
        return type(self), (self.box_length, self.skin)

    def _build_pairs(self, positions, reach, mobile):
        """Bound the cell grid by O(N) space and grow the output on overflow."""
        n = len(positions)
        if not mobile or n < 2:
            return np.empty((0, 2), dtype=np.intc)
        # Pad only the search. The exact physical cutoff is tested separately.
        # This covers rounding when the sum of two scaled radii is formed.
        skin = self.skin + 32. * np.finfo(float).eps * self.box_length
        span = 2. * max(0., reach.max()) + skin
        max_cells = min(8*n, np.iinfo(np.intc).max)
        side = int(min(np.cbrt(max_cells), self.box_length / span))
        if side < 3:
            side = 1  # With one or two cells per axis every cell is adjacent.
        scratch = np.empty(n + side**3, dtype=np.intc)
        possible = mobile*(mobile-1)//2 + mobile*(n-mobile)
        capacity = min(possible, max(8*n, self.pair_count + self.pair_count//4))
        while True:
            pairs = np.empty((capacity, 2), dtype=np.intc)
            count = _build(positions, reach, n, mobile, self.box_length, skin,
                           side, scratch, pairs, capacity)
            if count <= capacity:
                return pairs[:count]
            capacity = count

    def _remember(self, positions, reach, mobile, count):
        """Own the reference independently of mutable trial positions."""
        self._mobile = mobile
        self._reference = positions.copy()
        self._reach = reach.copy()
        self.pair_count = count
        self.rebuilds += 1


class VerletList(_PeriodicPairs):
    """Cache indices of nearby pairs in a cubic periodic cell.

    :param float box_length: Cell edge in Å.
    :param float skin: Positive extra search distance in Å.
    :raises RuntimeError: The loaded native library lacks the neighbor kernels.

    Each finite-range interaction owns its list. The attributes ``rebuilds``
    and ``pair_count`` count builds since initialization and stored candidate
    pairs, respectively. A restart restores only the configuration so the
    first force evaluation builds the list from the restored positions.
    """

    def _needs_build(self, positions, reach, mobile):
        """Bound the relative change of every distance by twice the largest move."""
        if (self._reference is None or mobile != self._mobile
                or not np.array_equal(reach, self._reach)):
            return True
        # The torus distance between endpoints is sufficient for a force
        # evaluated at discrete configurations, even across a periodic face.
        delta = positions - self._reference
        delta -= self.box_length * np.rint(delta / self.box_length)
        half = 0.5 * self.skin
        return np.any(np.einsum('ij,ij->i', delta, delta) >= half * half)

    def _rebuild(self, positions, reach, mobile, rows):
        """Match the dense traversal order, including its energy reduction blocks."""
        pairs = self._build_pairs(positions, reach, mobile)
        fixed = pairs[:, 1] >= mobile
        blocks = []
        for is_fixed, mask in ((False, ~fixed), (True, fixed)):
            group = pairs[mask]
            if not len(group):
                continue
            # Reuse the same row boundaries even when inactive neighbors move
            # through the physical cutoff between two list rebuilds.
            row_block = group[:, 0] // rows
            cuts = np.flatnonzero(row_block[1:] != row_block[:-1]) + 1
            blocks.extend((is_fixed, part) for part in np.split(group, cuts))
        self._blocks = blocks
        self._remember(positions, reach, mobile, len(pairs))

    def _current_blocks(self, positions, reach, mobile, rows):
        """Yield indices and fresh minimum-image vectors for each candidate block.

        Mobile centers precede fixed centers. Each site's search radius is
        half its same-species cutoff. Negative radii mark disabled sites.
        """
        n = len(positions)
        if (positions.shape != (n, 3) or reach.shape != (n,) or not 0 <= mobile <= n
                or n > np.iinfo(np.intc).max):
            raise ValueError("Invalid Verlet input dimensions")
        if not np.isfinite(positions).all() or not np.isfinite(reach).all():
            raise ValueError("Verlet positions and interaction radii must be finite")
        if self._needs_build(positions, reach, mobile):
            self._rebuild(positions, reach, mobile, rows)
        for fixed, pairs in self._blocks:
            p = np.empty((len(pairs), 3))
            _vectors(positions, pairs, len(pairs), mobile, self.box_length, p)
            yield fixed, pairs[:, 0], pairs[:, 1], p


class OverlapList(_PeriodicPairs):
    """Buffer possible hard-sphere contacts in original bead order.

    :param float box_length: Cubic box length in Å.
    :param float skin: Positive search buffer in Å.
    :raises RuntimeError: The native library lacks buffered contact searches.

    Use this object with :func:`pyBrown.bead.check_overlaps` or
    :func:`pyBrown.bead.reflect_sphere_step`. The current exclusion mask
    is applied during every test. Candidate indices include all sites,
    regardless of LJ parameters. The counters ``rebuilds``, ``pair_count``
    and ``fallbacks`` record builds, current candidates and queries that
    required a full scan since initialization or restart.
    """

    def __init__(self, box_length, skin):
        super().__init__(box_length, skin)
        if _overlaps is None or _contact is None:
            raise RuntimeError("Rebuild and reinstall libpyBrown for hard-sphere Verlet lists")
        self.fallbacks = 0

    def _search(self, q, radii, length, gap, excluded, step=None, hit=None):
        """Check a trial endpoint or an entire segment in one native call.

        A negative result means the previous build cannot guarantee coverage.
        Neither a rejected proposal nor a reflected segment has to be undone
        in the cache. Every query is validated against its own coordinates.
        """
        n = len(q)
        if (length != self.box_length or q.shape != (n, 3) or radii.shape != (n,)
                or n > np.iinfo(np.intc).max or not math.isfinite(gap) or excluded.size != n*n
                or (step is not None and (step.shape != q.shape or hit is None or hit.shape != (6,)))):
            raise ValueError("Invalid box length, gap or hard-sphere array dimensions")
        if step is None:
            buffered, full = _overlaps, lib.check_overlaps
            args = (q, radii, n, length, gap, excluded)
        else:
            buffered, full = _contact, lib.first_sphere_contact
            args = (q, step, radii, excluded, n, length, gap, hit)

        if self._reference is not None and n == self._mobile:
            result = buffered(*args, self._pairs, len(self._pairs), self._reference,
                              self._reach, self.skin)
            if result >= 0:
                return result

        # A negative gap may exceed a small bead's diameter. Never let it
        # turn that site into a disabled (negative) search radius.
        reach = radii if gap <= 0. else radii + 0.5 * gap
        if not np.isfinite(q).all() or not np.isfinite(reach).all() or (radii < 0.).any():
            raise ValueError("Hard-sphere lists require finite coordinates and nonnegative finite radii")
        origin = q
        if step is not None:
            # Short segments fit in a half-skin ball about their midpoint.
            # Longer segments use the full search, with the same noise draw.
            if np.any(np.einsum('ij,ij->i', step, step) >= self.skin * self.skin):
                self.fallbacks += 1
                return full(*args)
            origin = q + 0.5 * step
        # Treat all centers as mobile here to retain original bead indices.
        # The native mask excludes fixed-fixed and bonded pairs on each call.
        pairs = self._build_pairs(origin, reach, n)
        # Lower-triangle pairs arrive by increasing larger index. A stable
        # sort by smaller index restores the full scan's contact tie order.
        order = np.argsort(pairs[:, 1], kind='stable')
        self._pairs = np.ascontiguousarray(pairs[order, ::-1])
        self._remember(origin, reach, n, len(pairs))
        result = buffered(*args, self._pairs, len(self._pairs), self._reference,
                          self._reach, self.skin)
        if result < 0:  # roundoff at the exact half-skin boundary
            self.fallbacks += 1
            return full(*args)
        return result
