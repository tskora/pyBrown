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

static int is_there_bond_between(int* connection_matrix, int number_of_beads, int i, int j)
{
	return *(connection_matrix + i + number_of_beads*j);
}

// -------------------------------------------------------------------------------

/* sphinx:pair-exclusions
``check_overlaps`` reads a symmetric, row-major C ``int`` mask. A nonzero
entry skips the pair. For each eligible pair, the axis filter rejects
only separations outside the cutoff for both the direct and neighboring
images. The final minimum-image distance test includes equality.

The function returns 1 at the first overlap and 0 if all tested pairs
are clear. Radii, the extra gap and the cell edge use the same units.
*/
int check_overlaps(double* positions, double *as, int number_of_beads, double box_length, double overlap_treshold, int* connection_matrix)
{
	register int i = 0;
	register int j = 0;

	for (j = 0; j < number_of_beads; j++)
	{
		for (i = j + 1; i < number_of_beads; i++)
		{
			if ( is_there_bond_between(connection_matrix, number_of_beads, j, i) )
			{
				continue;
			}

			/* The axis filter and the exact PBC test share the inclusive cutoff. */
			const double cutoff = as[i] + as[j] + overlap_treshold;
			const double image_cutoff = box_length - cutoff;
			const double rx = positions[3*i] - positions[3*j];
			const double ry = positions[3*i+1] - positions[3*j+1];
			const double rz = positions[3*i+2] - positions[3*j+2];

			if ((fabs(rx) > cutoff && fabs(rx) < image_cutoff) ||
			    (fabs(ry) > cutoff && fabs(ry) < image_cutoff) ||
			    (fabs(rz) > cutoff && fabs(rz) < image_cutoff))
			{
				continue;
			}

			if (distance_pbc(rx, ry, rz, box_length) <= cutoff)
			{
				return 1;
			}
		}
	}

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
value of 0 leaves no usable event. Python maps the indices into mobile
coordinates and reflects the remaining displacement.
*/
/* Earliest intersection of a relative displacement segment with any
 * periodic image of a hard sphere. The caller limits each segment to at
 * most half a box per bead. Return (t, i, j, nx, ny, nz) in hit.
 * q and step have one row per bead, including zero steps for fixed beads. */
int first_sphere_contact(const double *q, const double *step, const double *radii,
                         const int *excluded, int count, double L, double gap,
                         double *hit)
{
	const double invL = 1.0 / L;
	/* Leave a roundoff margin because the overlap test rejects equality. */
	const double pad = 16.0 * DBL_EPSILON * L;
	double earliest = 1.0;
	int found = 0;
	for (int i = 0; i < count; ++i)
	for (int j = i + 1; j < count; ++j)
	{
		if (excluded[(size_t)i*count + j]) continue;
		const double radius = radii[i] + radii[j] + gap;
		if (radius <= 0.0) continue;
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
		if (k < 3) continue;
		const double vv = v[0]*v[0] + v[1]*v[1] + v[2]*v[2];
		if (vv == 0.0) continue;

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
	}
	return found;
}
