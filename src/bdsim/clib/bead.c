// pyBrown is a Brownian and Stokesian dynamics simulation tool
// Copyright (C) 2021  Tomasz Skora (tskora@ichf.edu.pl)
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see https://www.gnu.org/licenses.

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static double distance_pbc(double rx, double ry, double rz, double box_length);

// -------------------------------------------------------------------------------

/* sphinx:pair-geometry
The geometry kernels receive centers as contiguous rows ``[x, y, z]`` in Å.
For ``pointer_pbc_matrix`` the caller supplies a zero-filled array of
shape ``(N, N, 3)``. A single pass computes the upper triangle and writes
the opposite vector to the transposed entry. This preserves antisymmetry
even when two periodic images are equally close. The diagonal stays zero.

``pointer_immobile_pbc_matrix`` instead fills the entire rectangular array
of shape ``(M, K, 3)``. Its first index selects a mobile center and its
second a fixed center. No reverse entries are stored.
*/
void pointer_pbc_matrix(double* positions, int number_of_beads, double box_length, double* pointers)
{
	register int i = 0;
	register int j = 0;

	double* shifted_pointers;

	for (j = 0; j < number_of_beads; j++)
	{
		for (i = j + 1; i < number_of_beads; i++)
		{
			double temp[3];

			*temp = *(positions+3*i) - *(positions+3*j);

			while (*temp >= box_length/2.0)
			{
				*temp -= box_length;
			}
			while (*temp <= -box_length/2.0)
			{
				*temp += box_length;
			}

			*(temp+1) = *(positions+3*i+1) - *(positions+3*j+1);

			while (*(temp+1) >= box_length/2.0)
			{
				*(temp+1) -= box_length;
			}
			while (*(temp+1) <= -box_length/2.0)
			{
				*(temp+1) += box_length;
			}

			*(temp+2) = *(positions+3*i+2) - *(positions+3*j+2);

			while (*(temp+2) >= box_length/2.0)
			{
				*(temp+2) -= box_length;
			}
			while (*(temp+2) <= -box_length/2.0)
			{
				*(temp+2) += box_length;
			}

			shifted_pointers = pointers + 3*i + 3*j*number_of_beads;

			*shifted_pointers = *temp;

			*(shifted_pointers+1) = *(temp+1);

			*(shifted_pointers+2) = *(temp+2);

			shifted_pointers = pointers + 3*j + 3*i*number_of_beads;

			*shifted_pointers = -*temp;

			*(shifted_pointers+1) = -*(temp+1);

			*(shifted_pointers+2) = -*(temp+2);


		}
	}
}

// -------------------------------------------------------------------------------

void pointer_immobile_pbc_matrix(double* positions_mobile, double* positions_immobile, int number_of_mobile, int number_of_immobile, double box_length, double* pointers)
{
	register int i = 0;
	register int j = 0;

	double* shifted_pointers;

	for (j = 0; j < number_of_immobile; j++)
	{
		for (i = 0; i < number_of_mobile; i++)
		{
			double temp[3];

			*temp = *(positions_immobile+3*j) - *(positions_mobile+3*i);

			while (*temp >= box_length/2.0)
			{
				*temp -= box_length;
			}
			while (*temp <= -box_length/2.0)
			{
				*temp += box_length;
			}

			*(temp+1) = *(positions_immobile+3*j+1) - *(positions_mobile+3*i+1);

			while (*(temp+1) >= box_length/2.0)
			{
				*(temp+1) -= box_length;
			}
			while (*(temp+1) <= -box_length/2.0)
			{
				*(temp+1) += box_length;
			}

			*(temp+2) = *(positions_immobile+3*j+2) - *(positions_mobile+3*i+2);

			while (*(temp+2) >= box_length/2.0)
			{
				*(temp+2) -= box_length;
			}
			while (*(temp+2) <= -box_length/2.0)
			{
				*(temp+2) += box_length;
			}

			shifted_pointers = pointers + 3*j + 3*i*number_of_immobile;

			*shifted_pointers = *temp;

			*(shifted_pointers+1) = *(temp+1);

			*(shifted_pointers+2) = *(temp+2);

		}
	}
}

// -------------------------------------------------------------------------------

/* sphinx:verlet
The linked cells in ``build_verlet_pairs`` group mobile centers followed by
fixed centers. A pair is stored if its distance is at most the sum of its
two interaction radii plus the skin. A negative radius disables a site.
The cell edge is at least the largest search radius. Grids with fewer
than three cells per axis use one cell, so periodic neighbors are unique.

The integer scratch buffer holds one head per cell and one link per
center. Each row of the pair buffer contains two C integers. The return
value is the required number of pairs, even if it exceeds the capacity.
The caller then retries with a larger buffer. ``verlet_vectors`` recomputes
three displacement components per stored pair at the current positions.
Neither function retains any caller-owned pointers.
*/
static double verlet_image(double d, double length)
{
    /* Match pointer_pbc_matrix in the primary box and support coordinates
       supplied outside it without a loop over every crossed image. */
    if (fabs(d) > length) d = fmod(d, length);
    if (d > 0.5 * length) d -= length;
    if (d <= -0.5 * length) d += length;
    return d;
}

static int verlet_cell(double x, int side, double length)
{
    if (x >= length || x <= -length) x = fmod(x, length);
    if (x < 0.0) x += length;
    const int c = (int)((x / length) * side);
    return c < side ? c : 0;
}

static int compare_verlet_columns(const void *a, const void *b)
{
    /* All entries being sorted have the same mobile row. */
    return ((const int *)a)[1] - ((const int *)b)[1];
}

size_t build_verlet_pairs(const double *xyz, const double *reach, int n, int mobile,
                          double length, double skin, int side, int *scratch,
                          int *pairs, size_t capacity)
{
    const int cells = side * side * side;
    int *head = scratch;
    int *next = scratch + cells;
    size_t count = 0;
    for (int c = 0; c < cells; ++c) head[c] = -1;
    for (int i = 0; i < n; ++i) {
        if (reach[i] < 0.0) continue;
        const double *p = xyz + 3*(size_t)i;
        const int c = (verlet_cell(p[0], side, length) * side
                       + verlet_cell(p[1], side, length)) * side
                       + verlet_cell(p[2], side, length);
        next[i] = head[c];
        head[c] = i;
    }

    const int span = side == 1 ? 0 : 1;
    for (int i = 0; i < mobile; ++i) {
        if (reach[i] < 0.0) continue;
        const double *p = xyz + 3*(size_t)i;
        const int cx = verlet_cell(p[0], side, length);
        const int cy = verlet_cell(p[1], side, length);
        const int cz = verlet_cell(p[2], side, length);
        const size_t start = count;
        for (int dx = -span; dx <= span; ++dx) {
            const int x = (cx + dx + side) % side;
            for (int dy = -span; dy <= span; ++dy) {
                const int y = (cy + dy + side) % side;
                for (int dz = -span; dz <= span; ++dz) {
                    const int z = (cz + dz + side) % side;
                    const int cell = (x * side + y) * side + z;
                    for (int j = head[cell]; j >= 0; j = next[j]) {
                        /* Visit j < i for mobile pairs and all mobile-fixed pairs. */
                        if (j >= i && j < mobile) continue;
                        const double *q = xyz + 3*(size_t)j;
                        const double limit = reach[i] + reach[j] + skin;
                        const double rx = verlet_image(q[0] - p[0], length);
                        const double ry = verlet_image(q[1] - p[1], length);
                        const double rz = verlet_image(q[2] - p[2], length);
                        if (rx*rx + ry*ry + rz*rz > limit*limit) continue;
                        if (count < capacity) {
                            pairs[2*count] = i;
                            pairs[2*count+1] = j;
                        }
                        ++count;
                    }
                }
            }
        }
        /* Preserve the summation order of the dense reference. Sort only
           one row of neighbors at a time, independent of the cell order. */
        if (count <= capacity && count > start + 1)
            qsort(pairs + 2*start, count - start, 2*sizeof(int), compare_verlet_columns);
    }
    return count;
}

void verlet_vectors(const double *xyz, const int *pairs, size_t count,
                    int mobile, double length, double *out)
{
    for (size_t k = 0; k < count; ++k) {
        const int i = pairs[2*k], j = pairs[2*k+1];
        const double *p = xyz + 3*(size_t)i;
        const double *q = xyz + 3*(size_t)j;
        for (int axis = 0; axis < 3; ++axis) {
            double d = verlet_image(q[axis] - p[axis], length);
            /* The dense lower triangle negates the upper triangle. The
               rectangular mobile-fixed matrix chooses the positive tie. */
            if (j < mobile && d == 0.5 * length) d = -d;
            out[3*k+axis] = d;
        }
    }
}

// -------------------------------------------------------------------------------

/* sphinx:pair-exclusions
``check_overlaps`` reads a symmetric, row-major C ``int`` mask. A nonzero
entry skips the pair. For each eligible pair, the axis filter rejects
only separations outside the cutoff for both the direct and neighboring
images. The final minimum-image distance test includes equality.

The function returns 1 at the first overlap and 0 if all tested pairs
are clear. Radii, the extra gap and the cell edge use the same units.
The buffered variant, ``check_verlet_overlaps``, accepts a contiguous
array of C integer pairs in full bead order. Both searches call the
same function for the exclusion mask, axis filter and distance test.

The two buffered contact routines first check the reference centers and
search radii. They return -1 for a stale list before reading any stored
pair. Python then rebuilds the list or uses a full scan for a long path.
The unbuffered routines keep their original 0 or 1 return values.
*/
static inline int pair_overlaps(const double *positions, const double *radii,
                                int n, double length, double gap, const int *excluded,
                                int i, int j)
{
    /* The original scan reads the lower triangle of the symmetric mask. */
    if (excluded[(size_t)j*n + i]) return 0;
    const double cutoff = radii[i] + radii[j] + gap;
    const double image_cutoff = length - cutoff;
    const double *a = positions + 3*(size_t)i;
    const double *b = positions + 3*(size_t)j;
    const double rx = b[0] - a[0], ry = b[1] - a[1], rz = b[2] - a[2];
    if ((fabs(rx) > cutoff && fabs(rx) < image_cutoff) ||
        (fabs(ry) > cutoff && fabs(ry) < image_cutoff) ||
        (fabs(rz) > cutoff && fabs(rz) < image_cutoff)) return 0;
    return distance_pbc(rx, ry, rz, length) <= cutoff;
}

int check_overlaps(const double *positions, const double *radii, int n,
                   double length, double gap, const int *excluded)
{
    for (int i = 0; i < n; ++i)
    for (int j = i + 1; j < n; ++j)
        if (pair_overlaps(positions, radii, n, length, gap, excluded, i, j)) return 1;
    return 0;
}

/* Use a single image of the reference center for BOTH ends of the
 * segment. If both ends lie inside the same half-skin ball, convexity
 * bounds every intermediate point. A null step tests only the trial
 * endpoint, as needed for resampling. */
static inline int contacts_current(const double *q, const double *step,
                                   const double *radii, int n, double length,
                                   double gap, const double *reference,
                                   const double *reach, double skin)
{
    const double half = 0.5 * skin;
    const double half2 = half * half;
    const double extra = gap > 0.0 ? 0.5 * gap : 0.0;
    for (int i = 0; i < n; ++i) {
        if (radii[i] + extra != reach[i] || radii[i] < 0.0) return 0;
        const size_t k = 3*(size_t)i;
        double x = verlet_image(q[k]   - reference[k],   length);
        double y = verlet_image(q[k+1] - reference[k+1], length);
        double z = verlet_image(q[k+2] - reference[k+2], length);
        /* Reject non-finite differences as well as equality. */
        if (!(x*x + y*y + z*z < half2)) return 0;
        if (step) {
            x += step[k];
            y += step[k+1];
            z += step[k+2];
            if (!(x*x + y*y + z*z < half2)) return 0;
        }
    }
    return 1;
}

int check_verlet_overlaps(const double *positions, const double *radii, int n,
                          double length, double gap, const int *excluded,
                          const int *pairs, size_t count, const double *reference,
                          const double *reach, double skin)
{
    if (!contacts_current(positions, NULL, radii, n, length, gap, reference, reach, skin))
        return -1;
    for (size_t k = 0; k < count; ++k)
        if (pair_overlaps(positions, radii, n, length, gap, excluded,
                          pairs[2*k], pairs[2*k+1])) return 1;
    return 0;
}

// -------------------------------------------------------------------------------

static double distance_pbc(double rx, double ry, double rz, double box_length)
{
	while (rx >= box_length/2.0)
	{
		rx -= box_length;
	}
	while (rx <= -box_length/2.0)
	{
		rx += box_length;
	}
	while (ry >= box_length/2.0)
	{
		ry -= box_length;
	}
	while (ry <= -box_length/2.0)
	{
		ry += box_length;
	}
	while (rz >= box_length/2.0)
	{
		rz -= box_length;
	}
	while (rz <= -box_length/2.0)
	{
		rz += box_length;
	}


	return sqrt( rx*rx + ry*ry + rz*rz );
}

// -------------------------------------------------------------------------------

/* sphinx:contact-search
``first_sphere_contact`` searches a straight segment, including periodic
images. The caller limits each Cartesian displacement to half a box
length and supplies zero steps for fixed particles. With initial relative
position :math:`d` and relative displacement :math:`v`, a candidate time
is the smaller root of :math:`|d+t v|^2=R^2` in the interval ``[0, 1]``.
The search ignores receding pairs and resolves equal times in pair order.

On success the return value is 1 and the caller's six doubles hold
``(t, i, j, nx, ny, nz)``. Indices refer to the full bead list. The
normal points from the selected image of ``j`` towards ``i``. A return
value of 0 leaves no usable event. For ``first_verlet_contact``, the caller supplies
pairs in the same order, after bounding the entire swept segment. The two
routines apply the same intersection test. Python maps the indices into mobile
coordinates and reflects the remaining displacement.
*/
/* Keep the earliest hit, breaking ties by the order of the input pairs.
 * Only read hit[0] after the first successful intersection. */
static inline int consider_sphere_contact(const double *q, const double *step,
                                          const double *radii, const int *excluded,
                                          int count, double L, double gap, double *hit,
                                          int found, int i, int j)
{
	const double invL = 1.0 / L;
	/* Leave a roundoff margin because the overlap test rejects equality. */
	const double pad = 16.0 * DBL_EPSILON * L;
	double earliest = found ? hit[0] : 1.0;
	if (excluded[(size_t)i*count + j]) return found;
	const double radius = radii[i] + radii[j] + gap;
	if (radius <= 0.0) return found;
	const double R = radius + pad;
	double d[3], v[3];
	int k;
	/* Reject only when the whole swept segment misses on this axis.
	 * Checking the final distance alone would miss pass-throughs. */
	for (k = 0; k < 3; ++k)
	{
		d[k] = q[3*i+k] - q[3*j+k];
		v[k] = step[3*i+k] - step[3*j+k];
		const double reach = R + earliest*fabs(v[k]);
		if (fabs(d[k]) > reach && fabs(d[k]) < L - reach) break;
	}
	if (k < 3) return found;
	const double vv = v[0]*v[0] + v[1]*v[1] + v[2]*v[2];
	if (vv == 0.0) return found;

	/* Only enumerate image centres inside the padded bounding box.
	 * The closest image can change during the segment. */
	double lo[3], hi[3];
	for (k = 0; k < 3; ++k)
	{
		d[k] -= L * nearbyint(d[k] * invL);
		const double end = d[k] + earliest*v[k];
		lo[k] = ceil((fmin(d[k], end) - R) * invL);
		hi[k] = floor((fmax(d[k], end) + R) * invL);
	}
	for (double ix = lo[0]; ix <= hi[0]; ++ix)
	for (double iy = lo[1]; iy <= hi[1]; ++iy)
	for (double iz = lo[2]; iz <= hi[2]; ++iz)
	{
		const double x = d[0] - ix*L, y = d[1] - iy*L, z = d[2] - iz*L;
		const double b = x*v[0] + y*v[1] + z*v[2];
		if (b >= 0.0) continue;
		const double rr = x*x + y*y + z*z;
		/* A tangent with a clear endpoint needs no impulse. Otherwise
		 * the roundoff margin alone would deflect it by O(sqrt(eps)). */
		if (b*b <= vv*(rr - radius*radius) && rr + 2*b + vv > R*R) continue;
		const double c = rr - R*R;
		const double discriminant = b*b - vv*c;
		if (discriminant <= 0.0) continue;
		/* Stable smaller root of vv*t^2 + 2*b*t + c = 0. */
		const double t = fmax(0., c / (sqrt(discriminant) - b));
		if (t > earliest || (found && t == earliest)) continue;
		earliest = t;
		found = 1;
		hit[0] = t;
		hit[1] = i;
		hit[2] = j;
		hit[3] = (x + t*v[0])/R;
		hit[4] = (y + t*v[1])/R;
		hit[5] = (z + t*v[2])/R;
	}
	return found;
}

/* Earliest intersection of a relative displacement segment with any
 * periodic image of a hard sphere. The caller limits each segment to at
 * most half a box per bead. Return (t, i, j, nx, ny, nz) in hit.
 * q and step have one row per bead, including zero steps for fixed beads. */
int first_sphere_contact(const double *q, const double *step, const double *radii,
                         const int *excluded, int count, double L, double gap,
                         double *hit)
{
	int found = 0;
	for (int i = 0; i < count; ++i)
	for (int j = i + 1; j < count; ++j)
		found = consider_sphere_contact(q, step, radii, excluded, count, L, gap, hit, found, i, j);
	return found;
}

int first_verlet_contact(const double *q, const double *step, const double *radii,
                         const int *excluded, int count, double L, double gap,
                         double *hit, const int *pairs, size_t pair_count,
                         const double *reference, const double *reach, double skin)
{
	if (!contacts_current(q, step, radii, count, L, gap, reference, reach, skin))
		return -1;
	int found = 0;
	for (size_t k = 0; k < pair_count; ++k)
		found = consider_sphere_contact(q, step, radii, excluded, count, L, gap, hit,
		                                found, pairs[2*k], pairs[2*k+1]);
	return found;
}
