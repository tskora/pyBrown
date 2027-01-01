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

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef _OPENMP
#include <omp.h>
#endif

// LU decomoposition of a general matrix
void dgetrf_(int* M, int *N, double* A, int* lda, int* IPIV, int* INFO);

// generate inverse of a matrix given its LU decomposition
void dgetri_(int* N, double* A, int* lda, int* IPIV, double* WORK, int* lwork, int* INFO);

static inline double RPY_Mii_block(double a);

static void RPY_Mij_block(double ai, double aj, double rx, double ry, double rz, double* matrix);

static void RPY_Smith_Mii_block(double a, double box_length, double alpha, int m_max, int n_max, double* matrix);

static void RPY_Smith_Mij_block(double ai, double aj, double rx, double ry, double rz, double box_length, double alpha, int m_max, int n_max, double* matrix);

static void RPY_Smith_Oii_block(double a, double box_length, double alpha, int m_max, int n_max, double* matrix);

static void RPY_Smith_Qii_block(double a, double box_length, double alpha, int m_max, int n_max, double* matrix);

static void RPY_Smith_Oij_block(double sigmax, double sigmay, double sigmaz, double alpha, int m_max, int n_max, double* matrix);

static void RPY_Smith_Qij_block(double sigmax, double sigmay, double sigmaz, double alpha, int m_max, int n_max, double* matrix);

static void RPY_O_function(double rx, double ry, double rz, double* matrix);

static void RPY_Q_function(double rx, double ry, double rz, double* matrix);

static void RPY_2B_R_matrix(double ai, double aj, double rx, double ry, double rz, double dist2, double dist, double* R_matrix);

static void Cichocki_2B_R_correction(double* temp_2b, double* result_2b);

static double JO_XA11_term(double s, double l, double s2, double logs2, const double* powers);

static double JO_YA11_term(double s, double l, double s2, double logs2, const double* powers);

static double JO_XA12_term(double s, double l, double s2, double logs, const double* powers);

static double JO_YA12_term(double s, double l, double s2, double logs, const double* powers);

static double JO_Xf_polynomial(double l, int degree);

static double JO_Yf_polynomial(double l, int degree);

static double JO_Xg_polynomial(double l, int degree);

static double JO_Yg_polynomial(double l, int degree);

static void inverse_6x6(double* matrix);

static inline int results_position(int i, int j, int N);

// -------------------------------------------------------------------------------

/* sphinx:mobility-buffers
The Python wrapper supplies ``N`` radii and ``N(N-1)/2`` Cartesian
triples. For a pair ``j < i`` the triple is ``-pointers[j, i]`` in the
Python convention. Its zero-based position in the packed buffer is

.. math::

   p(j,i) = j(2N-j-1)/2 + i-j-1.

For four beads the pair order is ``01, 02, 03, 12, 13, 23``.
All three RPY routines return a dense, row-major ``(3N, 3N)`` matrix
through the final pointer. Internally a symmetric Cartesian block uses
six entries in the order ``xx, yy, zz, xy, xz, yz``.

The free-space and Smith wrappers pre-zero their output. The Beenakker
kernel fills the whole matrix and returns 0 on success or −1 on a
reciprocal-lattice allocation failure. The Python wrapper handles the
status before exposing the output array.
*/
void RPY_M_matrix(double* as, double* pointers, int number_of_beads, double* M_matrix)
{
	register int i = 0;
	register int j = 0;

	double* results = calloc(3*(number_of_beads*number_of_beads+number_of_beads), sizeof(double));

	int shift_results;

	int shift_pointers;

	double rx, ry, rz, diag;

	int r, I, I1, I2, J, J1, J2;

	int N = 3*number_of_beads;

	for (j = 0; j < number_of_beads; j++)
	{
		diag = RPY_Mii_block(*(as+j));

		shift_results = 6*results_position(j,j,number_of_beads);

		*(results + shift_results) = diag;
		*(results + shift_results + 1) = diag;
		*(results + shift_results + 2) = diag;

		for (i = j + 1; i < number_of_beads; i++)
		{
			/* RPY may leave off-diagonal entries untouched for contained spheres. */
			double Mij_values[6] = {0.0};

			shift_results = 6*results_position(i,j,number_of_beads);
			shift_pointers = 3*results_position(i-1,j,number_of_beads-1);

			rx = *(pointers + shift_pointers);
			ry = *(pointers + shift_pointers + 1);
			rz = *(pointers + shift_pointers + 2);

			RPY_Mij_block(*(as+i), *(as+j), rx, ry, rz, Mij_values);

			*(results + shift_results) = *Mij_values;
			*(results + shift_results + 1) = *(Mij_values + 1);
			*(results + shift_results + 2) = *(Mij_values + 2);
			*(results + shift_results + 3) = *(Mij_values + 3);
			*(results + shift_results + 4) = *(Mij_values + 4);
			*(results + shift_results + 5) = *(Mij_values + 5);

		}
	}

	for (j = 0; j < number_of_beads; j++)
	{
		r = 6*results_position(j, j, number_of_beads);
		J = 3*j;
		J1 = J + 1;
		J2 = J + 2;

		M_matrix[J + J*N] = results[r];
		M_matrix[J1 + J1*N] = results[r + 1];
		M_matrix[J2 + J2*N] = results[r + 2];

		for (i = j+1; i < number_of_beads; i++)
		{
			r = 6*results_position(i, j, number_of_beads);
			I = 3*i;
			I1 = I + 1;
			I2 = I + 2;

			M_matrix[I + J*N] = results[r];
			M_matrix[J + I*N] = results[r];
			M_matrix[I1 + J1*N] = results[r + 1];
			M_matrix[J1 + I1*N] = results[r + 1];
			M_matrix[I2 + J2*N] = results[r + 2];
			M_matrix[J2 + I2*N] = results[r + 2];
			M_matrix[I1 + J*N] = results[r + 3];
			M_matrix[I + J1*N] = results[r + 3];
			M_matrix[J + I1*N] = results[r + 3];
			M_matrix[J1 + I*N] = results[r + 3];
			M_matrix[I2 + J*N] = results[r + 4];
			M_matrix[I + J2*N] = results[r + 4];
			M_matrix[J + I2*N] = results[r + 4];
			M_matrix[J2 + I*N] = results[r + 4];
			M_matrix[I2 + J1*N] = results[r + 5];
			M_matrix[I1 + J2*N] = results[r + 5];
			M_matrix[J1 + I2*N] = results[r + 5];
			M_matrix[J2 + I1*N] = results[r + 5];
		}
	}

	free(results);
}

// -------------------------------------------------------------------------------

void RPY_Smith_M_matrix(double* as, double* pointers, double box_length, double alpha, int m_max, int n_max, int number_of_beads, double* M_matrix)
{
	register int i = 0;
	register int j = 0;

	int I, J, J1, J2, I1, I2, r, shift_results, shift_pointers;

	int N = 3*number_of_beads;

	double rx, ry, rz;

	double* results = calloc(3*(number_of_beads*number_of_beads+number_of_beads), sizeof(double));

	/* The first rows contain many more pairs than the last ones. */
#ifdef _OPENMP
	int threads = omp_get_max_threads();
	if (threads > (number_of_beads + 1)/2)
		threads = (number_of_beads + 1)/2;
	if (threads < 1)
		threads = 1;
	#pragma omp parallel for schedule(static,1) num_threads(threads) if(threads > 1) private(i, shift_results, shift_pointers, rx, ry, rz)
#endif
	for (j = 0; j < number_of_beads; j++)
	{
		/* Iteration-local storage: private to this OpenMP worker. */
		double vector[6] = {0.0};

		RPY_Smith_Mii_block(*(as+j), box_length, alpha, m_max, n_max, vector);

		shift_results = 6*results_position(j,j,number_of_beads);

		*(results + shift_results) = *vector;
		*(results + shift_results + 1) = *(vector + 1);
		*(results + shift_results + 2) = *(vector + 2);

		for (i = j + 1; i < number_of_beads; i++)
		{
			shift_results = 6*results_position(i,j,number_of_beads);
			shift_pointers = 3*results_position(i-1,j,number_of_beads-1);

			rx = *(pointers + shift_pointers);
			ry = *(pointers + shift_pointers + 1);
			rz = *(pointers + shift_pointers + 2);

			RPY_Smith_Mij_block(*(as+i), *(as+j), rx, ry, rz, box_length, alpha, m_max, n_max, vector);

			*(results + shift_results) = *vector;
			*(results + shift_results + 1) = *(vector + 1);
			*(results + shift_results + 2) = *(vector + 2);
			*(results + shift_results + 3) = *(vector + 3);
			*(results + shift_results + 4) = *(vector + 4);
			*(results + shift_results + 5) = *(vector + 5);
		}

	}

	for (j = 0; j < number_of_beads; j++)
	{
		r = 6*results_position(j, j, number_of_beads);
		J = 3*j;
		J1 = J + 1;
		J2 = J + 2;

		M_matrix[J + J*N] = results[r];
		M_matrix[J1 + J1*N] = results[r + 1];
		M_matrix[J2 + J2*N] = results[r + 2];
		M_matrix[J1 + J*N] = results[r + 3];
		M_matrix[J + J1*N] = results[r + 3];
		M_matrix[J2 + J*N] = results[r + 4];
		M_matrix[J + J2*N] = results[r + 4];
		M_matrix[J2 + J1*N] = results[r + 5];
		M_matrix[J1 + J2*N] = results[r + 5];

		for (i = j+1; i < number_of_beads; i++)
		{
			r = 6*results_position(i, j, number_of_beads);
			I = 3*i;
			I1 = I + 1;
			I2 = I + 2;

			M_matrix[I + J*N] = results[r];
			M_matrix[J + I*N] = results[r];
			M_matrix[I1 + J1*N] = results[r + 1];
			M_matrix[J1 + I1*N] = results[r + 1];
			M_matrix[I2 + J2*N] = results[r + 2];
			M_matrix[J2 + I2*N] = results[r + 2];
			M_matrix[I1 + J*N] = results[r + 3];
			M_matrix[I + J1*N] = results[r + 3];
			M_matrix[J + I1*N] = results[r + 3];
			M_matrix[J1 + I*N] = results[r + 3];
			M_matrix[I2 + J*N] = results[r + 4];
			M_matrix[I + J2*N] = results[r + 4];
			M_matrix[J + I2*N] = results[r + 4];
			M_matrix[J2 + I*N] = results[r + 4];
			M_matrix[I2 + J1*N] = results[r + 5];
			M_matrix[I1 + J2*N] = results[r + 5];
			M_matrix[J1 + I2*N] = results[r + 5];
			M_matrix[J2 + I1*N] = results[r + 5];
		}
	}

	free(results);
}

// -------------------------------------------------------------------------------

/* sphinx:pair-resistance
``JO_2B_R_matrix`` returns 18 doubles. The first six store the first
self block, the next six the second self block and the last six the
coupling block. Each uses the Cartesian order given above. The other
coupling block follows by symmetry.

The scalar resistance functions use :math:`s=2r/(a_i+a_j)` and the
radius ratio :math:`a_j/a_i`. The logarithms require :math:`s>2`.
The lubrication loop reuses its distance and squared distance when
calling the same two-body calculation.
*/
/* Reuse the distance already computed for the lubrication cutoff. */
static void JO_2B_R_matrix_geometry(double ai, double aj, double rx, double ry, double rz,
                                    double dist2, double dist, double* R_matrix)
{

	double s = 2*dist/(ai + aj);

	double l = aj/ai;

	/* All six scalar terms use the same separation. Do not cache across
	 * configurations and do not replace pow by a different recurrence. */
	double s2 = 1.0 - 4.0 / (s * s);
	double logs2 = log(s2);
	double logs = log((s + 2)/(s - 2));
	double powers[12];
	for (int m = 1; m < 12; m++)
		powers[m] = pow(2/s, m);

	double xa11l, ya11l, xa11linv, ya11linv, xa12l, ya12l;

	if (l == 1.0)
	{
		/* Equal radii: the inverse ratio is also one.  Use literal
		 * constants so the compiler can fold ratio-only polynomials. */
		xa11l = JO_XA11_term(s, 1.0, s2, logs2, powers);
		ya11l = JO_YA11_term(s, 1.0, s2, logs2, powers);
		xa11linv = xa11l;
		ya11linv = ya11l;
		xa12l = JO_XA12_term(s, 1.0, s2, logs, powers);
		ya12l = JO_YA12_term(s, 1.0, s2, logs, powers);
	}
	else
	{
		xa11l = JO_XA11_term(s, l, s2, logs2, powers);
		ya11l = JO_YA11_term(s, l, s2, logs2, powers);
		xa11linv = l * JO_XA11_term(s, 1/l, s2, logs2, powers);
		ya11linv = l * JO_YA11_term(s, 1/l, s2, logs2, powers);
		xa12l = JO_XA12_term(s, l, s2, logs, powers);
		ya12l = JO_YA12_term(s, l, s2, logs, powers);
	}

	double mult = 6 * M_PI * ai;

	int i;

	// block 00

	*R_matrix = xa11l*rx*rx/dist2 + ya11l*(1 - rx*rx/dist2); // 00

	*(R_matrix+1) = xa11l*ry*ry/dist2 + ya11l*(1 - ry*ry/dist2); // 11

	*(R_matrix+2) = xa11l*rz*rz/dist2 + ya11l*(1 - rz*rz/dist2); // 22

	*(R_matrix+3) = (xa11l - ya11l)*rx*ry/dist2; // 10

	*(R_matrix+4) = (xa11l - ya11l)*rx*rz/dist2; // 20

	*(R_matrix+5) = (xa11l - ya11l)*ry*rz/dist2; // 21

	// block 11

	*(R_matrix+6) = xa11linv*rx*rx/dist2 + ya11linv*(1 - rx*rx/dist2); // 33

	*(R_matrix+7) = xa11linv*ry*ry/dist2 + ya11linv*(1 - ry*ry/dist2); // 44

	*(R_matrix+8) = xa11linv*rz*rz/dist2 + ya11linv*(1 - rz*rz/dist2); // 55

	*(R_matrix+9) = (xa11linv - ya11linv)*rx*ry/dist2; // 43

	*(R_matrix+10) = (xa11linv - ya11linv)*rx*rz/dist2; // 53

	*(R_matrix+11) = (xa11linv - ya11linv)*ry*rz/dist2; // 54

	// block 10

	*(R_matrix+12) = xa12l*rx*rx/dist2 + ya12l*(1 - rx*rx/dist2); // 30

	*(R_matrix+13) = xa12l*ry*ry/dist2 + ya12l*(1 - ry*ry/dist2); // 41

	*(R_matrix+14) = xa12l*rz*rz/dist2 + ya12l*(1 - rz*rz/dist2); // 52

	*(R_matrix+15) = (xa12l - ya12l)*rx*ry/dist2; // 40

	*(R_matrix+16) = (xa12l - ya12l)*rx*rz/dist2; // 50

	*(R_matrix+17) = (xa12l - ya12l)*ry*rz/dist2; // 51

	for (i = 0; i < 18; i++)
	{
		*(R_matrix+i) *= mult;
	}
}

// -------------------------------------------------------------------------------

/* Standalone interface keeps its original ABI. */
void JO_2B_R_matrix(double ai, double aj, double rx, double ry, double rz, double* R_matrix)
{
	double dist2 = rx*rx + ry*ry + rz*rz;
	JO_2B_R_matrix_geometry(ai, aj, rx, ry, rz, dist2, sqrt(dist2), R_matrix);
}

// -------------------------------------------------------------------------------

/* Compute a pair independently of the global matrix.  The cutoff expression
 * and the arithmetic are deliberately unchanged from the serial kernel. */
static int lubrication_pair(double* as, double* pointers, int number_of_beads,
                            double cutoff_distance, int cichocki_correction,
                            int j, int i, double* results)
{
	double rx, ry, rz, dist2, dist;
	int shift_pointers = 3*results_position(i-1,j,number_of_beads-1);

	rx = *(pointers + shift_pointers);
	ry = *(pointers + shift_pointers + 1);
	rz = *(pointers + shift_pointers + 2);

	dist2 = rx*rx + ry*ry + rz*rz;
	dist = sqrt(dist2);

	if (!((dist - *(as+j) - *(as+i)) / (*(as+j) + *(as+i)) <= cutoff_distance))
		return 0;
	double nf2b[18] = {0.0};

	double ff2b[18] = {0.0};

	if (cichocki_correction)
	{
		double temp_nf2b[18] = {0.0};
		double temp_ff2b[18] = {0.0};

		JO_2B_R_matrix_geometry(*(as+j), *(as+i), rx, ry, rz, dist2, dist, temp_nf2b);
		Cichocki_2B_R_correction(temp_nf2b, nf2b);
		RPY_2B_R_matrix(*(as+j), *(as+i), rx, ry, rz, dist2, dist, temp_ff2b);
		Cichocki_2B_R_correction(temp_ff2b, ff2b);
	}
	else
	{
		JO_2B_R_matrix_geometry(*(as+j), *(as+i), rx, ry, rz, dist2, dist, nf2b);
		RPY_2B_R_matrix(*(as+j), *(as+i), rx, ry, rz, dist2, dist, ff2b);
	}

	for (int k = 0; k < 18; k++)
	{
		*(results+k) = *(nf2b+k) - *(ff2b+k);
	}
	return 1;
}

static void add_lubrication_pair(double* correction_matrix, int N, int j, int i, const double* results)
{
	int I, I1, I2, J, J1, J2, r;
	J = 3*j;
	J1 = J + 1;
	J2 = J + 2;

	correction_matrix[J + J*N] += results[0];
	correction_matrix[J1 + J1*N] += results[1];
	correction_matrix[J2 + J2*N] += results[2];
	correction_matrix[J1 + J*N] += results[3];
	correction_matrix[J + J1*N] += results[3];
	correction_matrix[J2 + J*N] += results[4];
	correction_matrix[J + J2*N] += results[4];
	correction_matrix[J2 + J1*N] += results[5];
	correction_matrix[J1 + J2*N] += results[5];

	r = 6;
	I = 3*i;
	I1 = I + 1;
	I2 = I + 2;

	correction_matrix[I + I*N] += results[r];
	correction_matrix[I1 + I1*N] += results[r + 1];
	correction_matrix[I2 + I2*N] += results[r + 2];
	correction_matrix[I1 + I*N] += results[r + 3];
	correction_matrix[I + I1*N] += results[r + 3];
	correction_matrix[I2 + I*N] += results[r + 4];
	correction_matrix[I + I2*N] += results[r + 4];
	correction_matrix[I2 + I1*N] += results[r + 5];
	correction_matrix[I1 + I2*N] += results[r + 5];

	r = 12;

	correction_matrix[I + J*N] += results[r];
	correction_matrix[J + I*N] += results[r];
	correction_matrix[I1 + J1*N] += results[r + 1];
	correction_matrix[J1 + I1*N] += results[r + 1];
	correction_matrix[I2 + J2*N] += results[r + 2];
	correction_matrix[J2 + I2*N] += results[r + 2];
	correction_matrix[I1 + J*N] += results[r + 3];
	correction_matrix[I + J1*N] += results[r + 3];
	correction_matrix[J + I1*N] += results[r + 3];
	correction_matrix[J1 + I*N] += results[r + 3];
	correction_matrix[I2 + J*N] += results[r + 4];
	correction_matrix[I + J2*N] += results[r + 4];
	correction_matrix[J + I2*N] += results[r + 4];
	correction_matrix[J2 + I*N] += results[r + 4];
	correction_matrix[I2 + J1*N] += results[r + 5];
	correction_matrix[I1 + J2*N] += results[r + 5];
	correction_matrix[J1 + I2*N] += results[r + 5];
	correction_matrix[J2 + I1*N] += results[r + 5];
}

/* sphinx:resistance-assembly
``JO_R_lubrication_correction_matrix`` **adds** pair increments to its
output buffer. Pass a zero-filled ``(3N, 3N)`` array to obtain the
correction alone. For every pair inside the inclusive gap cutoff, the
kernel subtracts the two-sphere RPY resistance from the Jeffrey–Onishi
resistance. If requested, it projects both terms onto relative motion
before subtraction.

Different pairs share diagonal blocks. OpenMP workers therefore compute
pair contributions in batches and one thread adds them in serial pair
order. Small systems and runs without scratch storage use the serial
loop directly.
*/
void JO_R_lubrication_correction_matrix(double* as, double* pointers, int number_of_beads, double cutoff_distance, int cichocki_correction, double* correction_matrix)
{
	int N = 3*number_of_beads;

#ifdef _OPENMP
	/* Compute batches of rows independently, then assemble serially in
	 * exactly the old pair order.  Bounded scratch (at most 64 rows)
	 * avoids both per-row synchronization and an extra O(N^2) matrix
	 * for large systems.  Each row has room for a sentinel after its pairs.
	 */
	int threads = omp_get_max_threads();
	if (threads > number_of_beads/8)
		threads = number_of_beads/8;
	if (threads > 1 && number_of_beads >= 32)
	{
		typedef struct {
			int i;
			double values[18];
		} Pair;
		const int batch_rows = number_of_beads < 64 ? number_of_beads : 64;
		size_t stride = (size_t)number_of_beads;
		Pair *scratch = calloc((size_t)batch_rows, stride * sizeof(Pair));
		if (scratch != NULL)
		{
			for (int first = 0; first < number_of_beads; first += batch_rows)
			{
				int last = first + batch_rows;
				if (last > number_of_beads)
					last = number_of_beads;
				#pragma omp parallel for schedule(static,1) num_threads(threads)
				for (int j = first; j < last; j++)
				{
					Pair *row = scratch + (size_t)(j-first)*stride;
					int count = 0;
					for (int i = j + 1; i < number_of_beads; i++)
					{
						if (lubrication_pair(as, pointers, number_of_beads, cutoff_distance, cichocki_correction, j, i, row[count].values))
							row[count++].i = i;
					}
					row[count].i = -1;
				}
				/* The implicit barrier above completes every pair before
				 * assembly.  Only this thread writes to the global matrix.
				 */
				for (int j = first; j < last; j++)
				{
					Pair *row = scratch + (size_t)(j-first)*stride;
					for (int k = 0; row[k].i >= 0; k++)
						add_lubrication_pair(correction_matrix, N, j, row[k].i, row[k].values);
				}
			}
			free(scratch);
			return;
		}
	}
#endif

	/* Serial path: also used for small systems, builds without OpenMP,
	 * and when allocation of the optional scratch space fails. */
	for (int j = 0; j < number_of_beads; j++)
	{
		for (int i = j + 1; i < number_of_beads; i++)
		{
			double results[18];
			if (lubrication_pair(as, pointers, number_of_beads, cutoff_distance, cichocki_correction, j, i, results))
				add_lubrication_pair(correction_matrix, N, j, i, results);
		}
	}
}

// -------------------------------------------------------------------------------

static inline double RPY_Mii_block(double a)
{
	return 1.0 / ( 6 * M_PI * a );
}

// -------------------------------------------------------------------------------

static void RPY_Mij_block(double ai, double aj, double rx, double ry, double rz, double* matrix)
{
	double al, as;

	if (ai > aj)
	{
		al = ai;
		as = aj;
	}
	else
	{
		al = aj;
		as = ai;
	}
	double dist2 = rx*rx + ry*ry + rz*rz;
	double dist = sqrt(dist2);
	double aij2 = ai*ai + aj*aj;

	if (dist > (ai + aj))
	{
		double coef1 = 1.0 / ( 8 * M_PI * dist );
		double coef2 = 1.0 + aij2 / ( 3 * dist2 );
		double coef3 = ( 1.0 - aij2 / dist2 ) / dist2;

		*matrix = coef1 * ( coef2 + coef3 * rx * rx );
		*(matrix+1) = coef1 * ( coef2 + coef3 * ry * ry );
		*(matrix+2) = coef1 * ( coef2 + coef3 * rz * rz );
		*(matrix+3) = coef1 * coef3 * rx * ry;
		*(matrix+4) = coef1 * coef3 * rx * rz;
		*(matrix+5) = coef1 * coef3 * ry * rz;
	}
	else if (dist <= (al - as))
	{
		double temp = 1.0 / ( 6 * M_PI * al );

		*matrix = temp;
		*(matrix+1) = temp;
		*(matrix+2) = temp;
	}
	else
	{
		double dist3 = dist2 * dist;

		double coef1 = 1.0 / ( 6 * M_PI * ai * aj );
		double coef2 = 16 * dist3 * ( ai + aj );
		double coef3 = (ai - aj) * (ai - aj) + 3*dist2;
		coef3 *= coef3;
		double coef4 = (coef2 - coef3) / 32 / dist3;
		double coef5 = ( (ai - aj)*(ai - aj) - dist2 );
		coef5 *= 3 * coef5;
		double coef6 = coef5 / ( 32 * dist3 ) / dist2;

		*matrix = coef1 * ( coef4 + coef6 * rx * rx );
		*(matrix+1) = coef1 * ( coef4 + coef6 * ry * ry );
		*(matrix+2) = coef1 * ( coef4 + coef6 * rz * rz );
		*(matrix+3) = coef1 * coef6 * rx * ry;
		*(matrix+4) = coef1 * coef6 * rx * rz;
		*(matrix+5) = coef1 * coef6 * ry * rz;
	}
}

// -------------------------------------------------------------------------------

static void RPY_Smith_Mii_block(double a, double box_length, double alpha, int m_max, int n_max, double* matrix)
{
	double coef1 = 1.0 / ( 6 * M_PI * a );
	double coef2 = 3 * a / ( 4 * box_length );
	double coef3 = a * a * a / ( 2 * box_length * box_length * box_length );

	double comp1[6] = {0.0};
	double comp2[6] = {0.0};

	RPY_Smith_Oii_block(a, box_length, alpha, m_max, n_max, comp1);
	RPY_Smith_Qii_block(a, box_length, alpha, m_max, n_max, comp2);

	*matrix = coef1 * ( 1.0 + coef2 * *comp1 + coef3 * *comp2 );
	*(matrix+1) = coef1 * ( 1.0 + coef2 * *(comp1+1) + coef3 * *(comp2+1) );
	*(matrix+2) = coef1 * ( 1.0 + coef2 * *(comp1+2) + coef3 * *(comp2+2) );

	*(matrix+3) = coef1 * ( coef2 * *(comp1+3) + coef3 * *(comp2+3) );
	*(matrix+4) = coef1 * ( coef2 * *(comp1+4) + coef3 * *(comp2+4) );
	*(matrix+5) = coef1 * ( coef2 * *(comp1+5) + coef3 * *(comp2+5) );

}

// -------------------------------------------------------------------------------

static void RPY_Smith_Mij_block(double ai, double aj, double rx, double ry, double rz, double box_length, double alpha, int m_max, int n_max, double* matrix)
{
	double dist2 = rx*rx + ry*ry + rz*rz;

	double sigmax = rx / box_length;
	double sigmay = ry / box_length;
	double sigmaz = rz / box_length;

	double coef1 = 1.0 / ( 6 * M_PI * ai );
	double coef2 = 3 * ai / ( 4 * box_length );
	double coef3;

	if (ai == aj)
	{
		coef3 = ai * ai * ai / ( 2 * box_length * box_length * box_length );
	}
	else
	{
		coef3 = ai * ( ai * ai + aj * aj ) / ( 4 * box_length * box_length * box_length );
	}

	double comp1[6] = {0.0};
	double comp2[6] = {0.0};

	RPY_Smith_Oij_block(sigmax, sigmay, sigmaz, alpha, m_max, n_max, comp1);
	RPY_Smith_Qij_block(sigmax, sigmay, sigmaz, alpha, m_max, n_max, comp2);

	*matrix = coef1 * ( coef2 * *comp1 + coef3 * *comp2 );
	*(matrix+1) = coef1 * ( coef2 * *(comp1+1) + coef3 * *(comp2+1) );
	*(matrix+2) = coef1 * ( coef2 * *(comp1+2) + coef3 * *(comp2+2) );
	*(matrix+3) = coef1 * ( coef2 * *(comp1+3) + coef3 * *(comp2+3) );
	*(matrix+4) = coef1 * ( coef2 * *(comp1+4) + coef3 * *(comp2+4) );
	*(matrix+5) = coef1 * ( coef2 * *(comp1+5) + coef3 * *(comp2+5) );


	if (dist2 < (ai + aj)*(ai + aj))
	{
		double dist = sqrt(dist2);

		double aij2 = ai*ai + aj*aj;

		double Aij[6] = {0.0};

		RPY_Mij_block(ai, aj, rx, ry, rz, Aij);

		*matrix += *(Aij);
		*(matrix+1) += *(Aij+1);
		*(matrix+2) += *(Aij+2);
		*(matrix+3) += *(Aij+3);
		*(matrix+4) += *(Aij+4);
		*(matrix+5) += *(Aij+5);

		coef1 = 1.0 / ( 8 * M_PI * dist );
		coef2 = 1.0 + aij2 / ( 3 * dist2 );
		coef3 = ( 1.0 - aij2 / dist2 ) / dist2;

		*matrix -= coef1 * ( coef2 + coef3 * rx * rx);
		*(matrix+1) -= coef1 * ( coef2 + coef3 * ry * ry );
		*(matrix+2) -= coef1 * ( coef2 + coef3 * rz * rz );
		*(matrix+3) -= coef1 * coef3 * rx * ry;
		*(matrix+4) -= coef1 * coef3 * rx * rz;
		*(matrix+5) -= coef1 * coef3 * ry * rz;

	}

}

// -------------------------------------------------------------------------------

static void RPY_Smith_Oii_block(double a, double box_length, double alpha, int m_max, int n_max, double* matrix)
{
	register int mx;
	register int my;
	register int mz;
	register int nx;
	register int ny;
	register int nz;

	double mlen, mlen2, nlen2, mult, temp;

	int mbis, mtris, nbis, ntris;

	double O_values[6] = {0.0};

	double sqrt_pi = sqrt(M_PI);

	double alpha2 = alpha * alpha;

	double mult0 = 2 * alpha / sqrt_pi;

	double exp_const = -M_PI*M_PI/alpha2;

	for (mx = -m_max; mx <= m_max; mx++)
	{
		mbis = m_max - abs(mx);
		for (my = -mbis; my <= mbis; my++)
		{
			mtris = mbis - abs(my);
			for (mz = -mtris; mz <= mtris; mz++)
			{
				if (!(mx==0 && my==0 && mz==0))
				{
					mlen2 = mx*mx + my*my + mz*mz;
					mlen = sqrt(mlen2);
					RPY_O_function(mx, my, mz, O_values);
					mult = erfc( alpha*mlen );

					*matrix += mult * *O_values;
					*(matrix+1) += mult * *(O_values+1);
					*(matrix+2) += mult * *(O_values+2);
					*(matrix+3) += mult * *(O_values+3);
					*(matrix+4) += mult * *(O_values+4);
					*(matrix+5) += mult * *(O_values+5);

					mult = mult0 * exp( - alpha2 * mlen2 ) / mlen2;

					*matrix += mult * mx * mx;
					*(matrix+1) += mult * my * my;
					*(matrix+2) += mult * mz * mz;
					*(matrix+3) += mult * mx * my;
					*(matrix+4) += mult * mx * mz;
					*(matrix+5) += mult * my * mz;
				}
			}
		}
	}

	mult0 = 2.0 / M_PI;

	for (nx = -n_max; nx <= n_max; nx++)
	{
		nbis = n_max - abs(nx);
		for (ny = -nbis; ny <= nbis; ny++)
		{
			ntris = nbis - abs(ny);
			for (nz = -ntris; nz <= ntris; nz++)
			{
				if (!(nx==0 && ny==0 && nz==0))
				{
					nlen2 = nx*nx + ny*ny + nz*nz;
					mult = mult0 / nlen2 * exp(exp_const * nlen2);
					temp = 1.0 / nlen2 - exp_const;

					*matrix += mult * ( 1.0 - temp * nx * nx );
					*(matrix+1) += mult * ( 1.0 - temp * ny * ny );
					*(matrix+2) += mult * ( 1.0 - temp * nz * nz );
					*(matrix+3) += mult * ( - temp * nx * ny );
					*(matrix+4) += mult * ( - temp * nx * nz );
					*(matrix+5) += mult * ( - temp * ny * nz );
				}
			}
		}
	}

	temp = 1.5 * alpha * a / ( sqrt_pi * box_length );

	*matrix -= temp;
	*(matrix+1) -= temp;
	*(matrix+2) -= temp;

}

// -------------------------------------------------------------------------------

static void RPY_Smith_Qii_block(double a, double box_length, double alpha, int m_max, int n_max, double* matrix)
{
	register int mx;
	register int my;
	register int mz;
	register int nx;
	register int ny;
	register int nz;

	double amlen, amlen2, expamlen2, mlen2, nlen2, mult;

	int mbis, mtris, nbis, ntris;

	double Q_values[6] = {0.0};

	double sqrt_pi = sqrt(M_PI);

	double alpha2 = alpha * alpha;

	double alpha3 = alpha * alpha2;

	double a3 = a * a * a;

	double box_length3 = box_length * box_length * box_length;

	double temp1 = 2 / sqrt_pi;

	double temp2 = 2 * alpha3;

	for (mx = -m_max; mx <= m_max; mx++)
	{
		mbis = m_max - abs(mx);
		for (my = -mbis; my <= mbis; my++)
		{
			mtris = mbis - abs(my);
			for (mz = -mtris; mz <= mtris; mz++)
			{
				if (!(mx==0 && my==0 && mz==0))
				{
					mlen2 = mx*mx + my*my + mz*mz;
					amlen = alpha * sqrt(mlen2);
					amlen2 = amlen * amlen;
					expamlen2 = exp( -amlen2 );
					RPY_Q_function(mx, my, mz, Q_values);
					mult = erfc( amlen ) + temp1 * amlen * expamlen2;

					*matrix += mult * *Q_values;
					*(matrix+1) += mult * *(Q_values+1);
					*(matrix+2) += mult * *(Q_values+2);
					*(matrix+3) += mult * *(Q_values+3);
					*(matrix+4) += mult * *(Q_values+4);
					*(matrix+5) += mult * *(Q_values+5);

					mult = temp1 * temp2 * expamlen2 / mlen2;

					*matrix -= mult * mx * mx;
					*(matrix+1) -= mult * my * my;
					*(matrix+2) -= mult * mz * mz;
					*(matrix+3) -= mult * mx * my;
					*(matrix+4) -= mult * mx * mz;
					*(matrix+5) -= mult * my * mz;
				}
			}
		}
	}

	temp1 = -M_PI * M_PI / alpha2;

	temp2 = 4 * M_PI;

	for (nx = -n_max; nx <= n_max; nx++)
	{
		nbis = n_max - abs(nx);
		for (ny = -nbis; ny <= nbis; ny++)
		{
			ntris = nbis - abs(ny);
			for (nz = -ntris; nz <= ntris; nz++)
			{
				if (!(nx==0 && ny==0 && nz==0))
				{
					nlen2 = nx*nx + ny*ny + nz*nz;
					mult = temp2 * exp( temp1 * nlen2 ) / nlen2;

					*matrix += mult * nx * nx;
					*(matrix+1) += mult * ny * ny;
					*(matrix+2) += mult * nz * nz;
					*(matrix+3) += mult * nx * ny;
					*(matrix+4) += mult * nx * nz;
					*(matrix+5) += mult * ny * nz;
				}
			}
		}
	}

	temp1 = alpha3 * a3 / ( box_length3 * 3.0 * sqrt_pi );

	*matrix -= temp1;
	*(matrix+1) -= temp1;
	*(matrix+2) -= temp1;

}

// -------------------------------------------------------------------------------

static void RPY_Smith_Oij_block(double sigmax, double sigmay, double sigmaz, double alpha, int m_max, int n_max, double* matrix)
{
	register int mx;
	register int my;
	register int mz;
	register int nx;
	register int ny;
	register int nz;

	double mslen, mslen2, nlen2, msx, msy, msz, nsdot, mult, mult2, exp_const;

	int mbis, mtris, nbis, ntris;

	double O_values[6] = {0.0};

	double alpha2 = alpha * alpha;

	double sqrt_pi = sqrt(M_PI);

	double temp = 2 * alpha / sqrt_pi;

	for (mx = -m_max; mx <= m_max; mx++)
	{
		mbis = m_max - abs(mx);
		for (my = -mbis; my <= mbis; my++)
		{
			mtris = mbis - abs(my);
			for (mz = -mtris; mz <= mtris; mz++)
			{
				msx = mx + sigmax;
				msy = my + sigmay;
				msz = mz + sigmaz;

				mslen2 = msx*msx + msy*msy + msz*msz;
				mslen = sqrt(mslen2);
				mult = erfc( alpha * mslen );
				RPY_O_function(msx, msy, msz, O_values);

				*matrix += mult * *O_values;
				*(matrix+1) += mult * *(O_values+1);
				*(matrix+2) += mult * *(O_values+2);
				*(matrix+3) += mult * *(O_values+3);
				*(matrix+4) += mult * *(O_values+4);
				*(matrix+5) += mult * *(O_values+5);

				mult = temp * exp( -alpha2 * mslen2 ) / mslen2;

				*matrix += mult * msx * msx;
				*(matrix+1) += mult * msy * msy;
				*(matrix+2) += mult * msz * msz;
				*(matrix+3) += mult * msx * msy;
				*(matrix+4) += mult * msx * msz;
				*(matrix+5) += mult * msy * msz;
			}
		}
	}

	temp = M_PI * M_PI / alpha2;

	double temp2 = 2.0 / M_PI;

	for (nx = -n_max; nx <= n_max; nx++)
	{
		nbis = n_max - abs(nx);
		for (ny = -nbis; ny <= nbis; ny++)
		{
			ntris = nbis - abs(ny);
			for (nz = -ntris; nz <= ntris; nz++)
			{
				if (!(nx==0 && ny==0 && nz==0))
				{	
					nlen2 = nx*nx + ny*ny + nz*nz;
					nsdot = nx*sigmax + ny*sigmay + nz*sigmaz;
					exp_const = temp * nlen2;
					mult = temp2 / nlen2 * exp( -exp_const ) * cos(2 * M_PI * nsdot );
					mult2 = (1.0 + exp_const) / nlen2;

					*matrix += mult * ( 1.0 - mult2 * nx * nx );
					*(matrix+1) += mult * ( 1.0 - mult2 * ny * ny );
					*(matrix+2) += mult * ( 1.0 - mult2 * nz * nz );
					*(matrix+3) += mult * ( - mult2 * nx * ny );
					*(matrix+4) += mult * ( - mult2 * nx * nz );
					*(matrix+5) += mult * ( - mult2 * ny * nz );
				}
			}
		}
	}

}

// -------------------------------------------------------------------------------

static void RPY_Smith_Qij_block(double sigmax, double sigmay, double sigmaz, double alpha, int m_max, int n_max, double* matrix)
{
	register int mx;
	register int my;
	register int mz;
	register int nx;
	register int ny;
	register int nz;

	double amslen, amslen2, mslen2, expamslen2, nlen2, msx, msy, msz, nsdot, mult;

	int mbis, mtris, nbis, ntris;

	double Q_values[6] = {0.0};

	double alpha2 = alpha * alpha;

	double alpha3 = alpha2 * alpha;

	double sqrt_pi = sqrt(M_PI);

	double temp1 = 2.0 / sqrt_pi;

	double temp2 = 4 * alpha3 / sqrt_pi;

	for (mx = -m_max; mx <= m_max; mx++)
	{
		mbis = m_max - abs(mx);
		for (my = -mbis; my <= mbis; my++)
		{
			mtris = mbis - abs(my);
			for (mz = -mtris; mz <= mtris; mz++)
			{
				msx = mx + sigmax;
				msy = my + sigmay;
				msz = mz + sigmaz;

				mslen2 = msx*msx + msy*msy + msz*msz;
				amslen = alpha * sqrt(mslen2);
				amslen2 = amslen * amslen;
				expamslen2 = exp( -amslen2 );
				mult = erfc( amslen ) + temp1 * amslen * expamslen2;
				RPY_Q_function(msx, msy, msz, Q_values);

				*matrix += mult * *Q_values;
				*(matrix+1) += mult * *(Q_values+1);
				*(matrix+2) += mult * *(Q_values+2);
				*(matrix+3) += mult * *(Q_values+3);
				*(matrix+4) += mult * *(Q_values+4);
				*(matrix+5) += mult * *(Q_values+5);

				mult = temp2 * expamslen2 / mslen2;

				*matrix -= mult * msx * msx;
				*(matrix+1) -= mult * msy * msy;
				*(matrix+2) -= mult * msz * msz;
				*(matrix+3) -= mult * msx * msy;
				*(matrix+4) -= mult * msx * msz;
				*(matrix+5) -= mult * msy * msz;
			}
		}
	}

	temp1 = -M_PI*M_PI/alpha2;

	temp2 = 4 * M_PI;

	for (nx = -n_max; nx <= n_max; nx++)
	{
		nbis = n_max - abs(nx);
		for (ny = -nbis; ny <= nbis; ny++)
		{
			ntris = nbis - abs(ny);
			for (nz = -ntris; nz <= ntris; nz++)
			{
				if (!(nx==0 && ny==0 && nz==0))
				{
					nlen2 = nx*nx + ny*ny + nz*nz;
					nsdot = nx*sigmax + ny*sigmay + nz*sigmaz;
					mult = temp2 * exp(temp1 * nlen2) * cos(2*M_PI*nsdot) / nlen2;

					*matrix += mult * nx * nx;
					*(matrix+1) += mult * ny * ny;
					*(matrix+2) += mult * nz * nz;
					*(matrix+3) += mult * nx * ny;
					*(matrix+4) += mult * nx * nz;
					*(matrix+5) += mult * ny * nz;
				}
			}
		}
	}

}

// -------------------------------------------------------------------------------

static void RPY_O_function(double rx, double ry, double rz, double* matrix)
{
	double dist2 = rx*rx + ry*ry + rz*rz;

	double dist = sqrt(dist2);

	double dist3 = dist2 * dist;

	*matrix = ( 1 + rx*rx / dist2 ) / dist;

	*(matrix+1) = ( 1 + ry*ry / dist2 ) / dist;

	*(matrix+2) = ( 1 + rz*rz / dist2 ) / dist;

	*(matrix+3) = rx*ry / dist3;

	*(matrix+4) = rx*rz / dist3;

	*(matrix+5) = ry*rz / dist3;
}

// -------------------------------------------------------------------------------

static void RPY_Q_function(double rx, double ry, double rz, double* matrix)
{
	double dist2 = rx*rx + ry*ry + rz*rz;

	double dist = sqrt(dist2);

	double dist3 = dist2 * dist;

	double dist5 = dist3 * dist2;

	*matrix = ( 1 - 3 * rx*rx / dist2 ) / dist3;

	*(matrix+1) = ( 1 - 3 * ry*ry / dist2 ) / dist3;

	*(matrix+2) = ( 1 - 3 * rz*rz / dist2 ) / dist3;

	*(matrix+3) = -3 * rx*ry / dist5;

	*(matrix+4) = -3 * rx*rz / dist5;

	*(matrix+5) = -3 * ry*rz / dist5;
}

// -------------------------------------------------------------------------------

/* Keep the original inverse for overlapping/degenerate configurations. */
static void RPY_2B_R_matrix_lapack(double ai, double aj, double rx, double ry, double rz, double* R_matrix)
{
	double Mi = RPY_Mii_block(ai);

	double Mj = RPY_Mii_block(aj);

	double Mij[6] = {0.0};

	RPY_Mij_block(ai, aj, rx, ry, rz, Mij);

	double matrix[6*6] = {0.0};

	*matrix = Mi;
	*(matrix+7) = Mi;
	*(matrix+14) = Mi;
	*(matrix+21) = Mj;
	*(matrix+28) = Mj;
	*(matrix+35) = Mj;

	*(matrix+3) = *(Mij);
	*(matrix+4) = *(Mij+3);
	*(matrix+5) = *(Mij+4);
	*(matrix+9) = *(Mij+3);
	*(matrix+10) = *(Mij+1);
	*(matrix+11) = *(Mij+5);
	*(matrix+15) = *(Mij+4);
	*(matrix+16) = *(Mij+5);
	*(matrix+17) = *(Mij+2);

	*(matrix+18) = *(Mij);
	*(matrix+19) = *(Mij+3);
	*(matrix+20) = *(Mij+4);
	*(matrix+24) = *(Mij+3);
	*(matrix+25) = *(Mij+1);
	*(matrix+26) = *(Mij+5);
	*(matrix+30) = *(Mij+4);
	*(matrix+31) = *(Mij+5);
	*(matrix+32) = *(Mij+2);

	inverse_6x6(matrix);

	// block 00

	*R_matrix = *matrix;
	*(R_matrix+1) = *(matrix+7);
	*(R_matrix+2) = *(matrix+14);
	*(R_matrix+3) = *(matrix+6);
	*(R_matrix+4) = *(matrix+12);
	*(R_matrix+5) = *(matrix+13);

	// block 11

	*(R_matrix+6) = *(matrix+21);
	*(R_matrix+7) = *(matrix+28);
	*(R_matrix+8) = *(matrix+35);
	*(R_matrix+9) = *(matrix+27);
	*(R_matrix+10) = *(matrix+33);
	*(R_matrix+11) = *(matrix+34);

	// block 10

	*(R_matrix+12) = *(matrix+3);
	*(R_matrix+13) = *(matrix+10);
	*(R_matrix+14) = *(matrix+17);
	*(R_matrix+15) = *(matrix+9);
	*(R_matrix+16) = *(matrix+15);
	*(R_matrix+17) = *(matrix+16);

}

// -------------------------------------------------------------------------------

/* For separated spheres, the cross mobility has two eigenvalues, along
 * and perpendicular to the line of centres.  Each direction reduces the
 * 6x6 inverse to a symmetric 2x2 inverse in particle space.
 * Output order per block: xx, yy, zz, xy, xz, yz; blocks: ii, jj, ji.
 */
static void RPY_2B_R_matrix(double ai, double aj, double rx, double ry, double rz, double dist2, double dist, double* R_matrix)
{
	if (!(ai > 0.0 && aj > 0.0 && dist > ai + aj && isfinite(dist)))
	{
		RPY_2B_R_matrix_lapack(ai, aj, rx, ry, rz, R_matrix);
		return;
	}

	double Mi = RPY_Mii_block(ai);
	double Mj = RPY_Mii_block(aj);
	double ratio = (ai*ai + aj*aj) / dist2;
	double coef = 1.0 / (8 * M_PI * dist);
	double c_perp = coef * (1.0 + ratio / 3.0);
	double c_para = coef * (2.0 - 2.0 * ratio / 3.0);
	double det_perp = Mi*Mj - c_perp*c_perp;
	double det_para = Mi*Mj - c_para*c_para;
	if (!(det_perp > 0.0 && det_para > 0.0 && isfinite(det_perp) && isfinite(det_para)))
	{
		RPY_2B_R_matrix_lapack(ai, aj, rx, ry, rz, R_matrix);
		return;
	}

	double perp[3] = {Mj / det_perp, Mi / det_perp, -c_perp / det_perp};
	double para[3] = {Mj / det_para, Mi / det_para, -c_para / det_para};
	double ux = rx / dist, uy = ry / dist, uz = rz / dist;
	double projector[6] = {ux*ux, uy*uy, uz*uz, ux*uy, ux*uz, uy*uz};
	for (int block = 0; block < 3; block++)
	{
		double delta = para[block] - perp[block];
		for (int k = 0; k < 6; k++)
			R_matrix[6*block+k] = (k < 3 ? perp[block] : 0.0) + delta * projector[k];
	}
}

// -------------------------------------------------------------------------------

static void Cichocki_2B_R_correction(double* temp_2b, double* result_2b)
{
	*result_2b = ( *temp_2b + *(temp_2b + 6) - 2 * *(temp_2b + 12) ) / 4;
	*(result_2b + 1) = ( *(temp_2b + 1) + *(temp_2b + 7) - 2 * *(temp_2b + 13) ) / 4;
	*(result_2b + 2) = ( *(temp_2b + 2) + *(temp_2b + 8) - 2 * *(temp_2b + 14) ) / 4;
	*(result_2b + 3) = ( *(temp_2b + 3) + *(temp_2b + 9) - 2 * *(temp_2b + 15) ) / 4;
	*(result_2b + 4) = ( *(temp_2b + 4) + *(temp_2b + 10) - 2 * *(temp_2b + 16) ) / 4;
	*(result_2b + 5) = ( *(temp_2b + 5) + *(temp_2b + 11) - 2 * *(temp_2b + 17) ) / 4;
	*(result_2b + 6) = ( *temp_2b + *(temp_2b + 6) - 2 * *(temp_2b + 12) ) / 4;
	*(result_2b + 7) = ( *(temp_2b + 1) + *(temp_2b + 7) - 2 * *(temp_2b + 13) ) / 4;
	*(result_2b + 8) = ( *(temp_2b + 2) + *(temp_2b + 8) - 2 * *(temp_2b + 14) ) / 4;
	*(result_2b + 9) = ( *(temp_2b + 3) + *(temp_2b + 9) - 2 * *(temp_2b + 15) ) / 4;
	*(result_2b + 10) = ( *(temp_2b + 4) + *(temp_2b + 10) - 2 * *(temp_2b + 16) ) / 4;
	*(result_2b + 11) = ( *(temp_2b + 5) + *(temp_2b + 11) - 2 * *(temp_2b + 17) ) / 4;
	*(result_2b + 12) = ( 2 * *(temp_2b + 12) - *temp_2b - *(temp_2b + 6) ) / 4;
	*(result_2b + 13) = ( 2 * *(temp_2b + 13) - *(temp_2b + 1) - *(temp_2b + 7) ) / 4;
	*(result_2b + 14) = ( 2 * *(temp_2b + 14) - *(temp_2b + 2) - *(temp_2b + 8) ) / 4;
	*(result_2b + 15) = ( 2 * *(temp_2b + 15) - *(temp_2b + 3) - *(temp_2b + 9) ) / 4;
	*(result_2b + 16) = ( 2 * *(temp_2b + 16) - *(temp_2b + 4) - *(temp_2b + 10) ) / 4;
	*(result_2b + 17) = ( 2 * *(temp_2b + 17) - *(temp_2b + 5) - *(temp_2b + 11) ) / 4;
}

// -------------------------------------------------------------------------------

static double JO_XA11_term(double s, double l, double s2, double logs2, const double* powers)
{
	double XA11_value = 0.0;

	int m, m1;

	double mult;

	XA11_value += JO_Xg_polynomial(l, 1)/s2;

	XA11_value -= JO_Xg_polynomial(l, 2)*logs2;

	XA11_value -= JO_Xg_polynomial(l, 3)*s2*logs2;

	XA11_value += JO_Xf_polynomial(l, 0) - JO_Xg_polynomial(l, 1);

	for (m = 1; m < 12; m++)
	{
		if (m % 2 == 1)
		{
			continue;
		}
		else
		{
			if (m == 2)
			{
				m1 = -2;
			}
			else
			{
				m1 = m - 2;
			}
			
			mult = powers[m];

			XA11_value += mult * ( pow(2, -m) * pow(1+l, -m) * JO_Xf_polynomial(l, m) - JO_Xg_polynomial(l, 1) );

			XA11_value += mult * ( 4.0 / ( m * m1 ) * JO_Xg_polynomial(l, 3) - 2.0 / m * JO_Xg_polynomial(l, 2) );
		}
	}

	return XA11_value;
}

// -------------------------------------------------------------------------------

static double JO_YA11_term(double s, double l, double s2, double logs2, const double* powers)
{
	double YA11_value = 0.0;

	int m, m1;

	double mult;

	YA11_value -= JO_Yg_polynomial(l, 2)*logs2;

	YA11_value -= JO_Yg_polynomial(l, 3)*s2*logs2;

	YA11_value += JO_Yf_polynomial(l, 0);

	for (m = 1; m < 12; m++)
	{
		if (m % 2 == 1)
		{
			continue;
		}
		else
		{
			if (m == 2)
			{
				m1 = -2;
			}
			else
			{
				m1 = m - 2;
			}

			mult = powers[m];

			YA11_value += mult * ( pow(2, -m)*pow(1+l, -m)*JO_Yf_polynomial(l, m) - 2.0/m*JO_Yg_polynomial(l, 2) );

			YA11_value += mult*4.0/(m*m1)*JO_Yg_polynomial(l, 3);
		}
	}

	return YA11_value;
}

// -------------------------------------------------------------------------------

static double JO_XA12_term(double s, double l, double s2, double logs, const double* powers)
{
	double XA12_value = 0.0;

	int m, m1;

	double mult;

	XA12_value += 2.0/s*JO_Xg_polynomial(l, 1)/s2;

	XA12_value += JO_Xg_polynomial(l, 2)*logs;

	XA12_value += JO_Xg_polynomial(l, 3)*s2*logs + 4*JO_Xg_polynomial(l, 3)/s;

	for (m = 1; m < 12; m++)
	{
		if (m % 2 == 0)
		{
			continue;
		}
		else
		{
			if (m == 2)
			{
				m1 = -2;
			}
			else
			{
				m1 = m - 2;
			}

			mult = powers[m];

			XA12_value += mult * ( pow(2, -m)*pow(1 + l, -m)*JO_Xf_polynomial(l, m) - JO_Xg_polynomial(l, 1) );

			XA12_value += mult * ( 4.0/(m*m1) * JO_Xg_polynomial(l, 3) - 2.0 / m * JO_Xg_polynomial(l, 2) );
		}

	}

	return -XA12_value;
}

// -------------------------------------------------------------------------------

static double JO_YA12_term(double s, double l, double s2, double logs, const double* powers)
{
	double YA12_value = 0.0;

	int m, m1;

	double mult;

	YA12_value += JO_Yg_polynomial(l, 2)*logs;

	YA12_value += JO_Yg_polynomial(l, 3)*s2*logs;

	YA12_value += 4*JO_Yg_polynomial(l, 3)/s;

	for (m = 1; m < 12; m++)
	{
		if (m % 2 == 0)
		{
			continue;
		}
		else
		{
			if (m == 2)
			{
				m1 = -1;
			}
			else
			{
				m1 = m - 2;
			}

			mult = powers[m];

			YA12_value += mult*(pow(2, -m)*pow(1+l, -m)*JO_Yf_polynomial(l, m) - 2.0/m*JO_Yg_polynomial(l, 2));

			YA12_value += mult*(4.0/(m*m1)*JO_Yg_polynomial(l, 3));
		}
	}

	return -YA12_value;
}

// -------------------------------------------------------------------------------

static double JO_Xf_polynomial(double l, int degree)
{
	double Xf_value;
	double l2, l3, l4, l5, l6, l7, l8, l9, l10;

	switch(degree)
	{
		case 0:
			Xf_value = 1;
			break;
		case 1:
			Xf_value = 3*l;
			break;
		case 2:
			Xf_value = 9*l;
			break;
		case 3:
			l2 = l*l;
			l3 = l2*l; 
			Xf_value = -4*l + 27*l2 - 4*l3;
			break;
		case 4:
			l2 = l*l;
			l3 = l2*l;
			Xf_value = -24*l + 81*l2 + 36*l3;
			break;
		case 5:
			l2 = l*l;
			l3 = l2*l;
			l4 = l2*l2;
			Xf_value = 72*l2 + 243*l3 + 72*l4;
			break;
		case 6:
			l2 = l*l;
			l3 = l2*l;
			l4 = l2*l2;
			l5 = l3*l2;
			Xf_value = 16*l + 108*l2 + 281*l3 + 648*l4 + 144*l5;
			break;
		case 7:
			l2 = l*l;
			l3 = l2*l;
			l4 = l2*l2;
			l5 = l3*l2;
			l6 = l3*l3;
			Xf_value = 288*l2 + 1620*l3 + 1515*l4 + 1620*l5 + 288*l6;
			break;
		case 8:
			l2 = l*l;
			l3 = l2*l;
			l4 = l2*l2;
			l5 = l3*l2;
			l6 = l3*l3;
			l7 = l4*l3;
			Xf_value = 576*l2 + 4848*l3 + 5409*l4 + 4524*l5 + 3888*l6 + 576*l7;
			break;
		case 9:
			l2 = l*l;
			l3 = l2*l;
			l4 = l2*l2;
			l5 = l3*l2;
			l6 = l3*l3;
			l7 = l4*l3;
			l8 = l4*l4;
			Xf_value = 1152*l2 + 9072*l3 + 14752*l4 + 26163*l5 + 14752*l6 + 9072*l7 + 1152*l8;
			break;
		case 10:
			l2 = l*l;
			l3 = l2*l;
			l4 = l2*l2;
			l5 = l3*l2;
			l6 = l3*l3;
			l7 = l4*l3;
			l8 = l4*l4;
			l9 = l5*l4;
			Xf_value = 2304*l2 + 20736*l3 + 42804*l4 + 115849*l5 + 76176*l6 + 39264*l7 + 20736*l8 + 2304*l9;
			break;
		case 11:
			l2 = l*l;
			l3 = l2*l;
			l4 = l2*l2;
			l5 = l3*l2;
			l6 = l3*l3;
			l7 = l4*l3;
			l8 = l4*l4;
			l9 = l5*l4;
			l10 = l5*l5;
			Xf_value = 4608*l2 + 46656*l3 + 108912*l4 + 269100*l5 + 319899*l6 + 269100*l7 + 108912*l8 + 46656*l9 + 4608*l10;
			break;
	}

	return Xf_value;
}

// -------------------------------------------------------------------------------

static double JO_Yf_polynomial(double l, int degree)
{
	double Yf_value;
	double l2, l3, l4, l5, l6, l7, l8, l9, l10;

	switch(degree)
	{
		case 0:
			Yf_value = 1;
			break;
		case 1:
			Yf_value = 3.0/2*l;
			break;
		case 2:
			Yf_value = 9.0/4*l;
			break;
		case 3:
			l2 = l*l;
			l3 = l2*l;
			Yf_value = 2*l + 3.375*l2 + 2*l3;
			break;
		case 4:
			l2 = l*l;
			l3 = l2*l;
			Yf_value = 6*l + 5.0625*l2 + 18*l3;
			break;
		case 5:
			l2 = l*l;
			l3 = l2*l;
			l4 = l2*l2;
			Yf_value = 31.5*l2 + 7.59375*l3 + 31.5*l4;
			break;
		case 6:
			l2 = l*l;
			l3 = l2*l;
			l4 = l2*l2;
			l5 = l3*l2;
			Yf_value = 4*l + 54*l2 + 19.390625*l3 + 81*l4 + 72*l5;
			break;
		case 7:
			l2 = l*l;
			l3 = l2*l;
			l4 = l2*l2;
			l5 = l3*l2;
			l6 = l3*l3;
			Yf_value = 144*l2 + 131.625*l3 + 149.0859375*l4 + 131.625*l5 + 144*l6;
			break;
		case 8:
			l2 = l*l;
			l3 = l2*l;
			l4 = l2*l2;
			l5 = l3*l2;
			l6 = l3*l3;
			l7 = l4*l3;
			Yf_value = 279*l2 + 532.625*l3 + 493.62890625*l4 - 14.625*l5 + 648*l6 + 288*l7;
			break;
		case 9:
			l2 = l*l;
			l3 = l2*l;
			l4 = l2*l2;
			l5 = l3*l2;
			l6 = l3*l3;
			l7 = l4*l3;
			l8 = l4*l4;
			Yf_value = 576*l2 + 1134*l3 + 1888.84375*l4 + 1496.443359375*l5 + 1888.84375*l6 + 1134*l7 + 576*l8;
			break;
		case 10:
			l2 = l*l;
			l3 = l2*l;
			l4 = l2*l2;
			l5 = l3*l2;
			l6 = l3*l3;
			l7 = l4*l3;
			l8 = l4*l4;
			l9 = l5*l4;
			Yf_value = 1152*l2 + 1964.25*l3 + 6155.4375*l4 + 10301.1650390625*l5 + 8452.125*l6 - 175.5*l7 + 3888*l8 + 1152*l9;
			break;
		case 11:
			l2 = l*l;
			l3 = l2*l;
			l4 = l2*l2;
			l5 = l3*l2;
			l6 = l3*l3;
			l7 = l4*l3;
			l8 = l4*l4;
			l9 = l5*l4;
			l10 = l5*l5;
			Yf_value = 2304*l2 + 7128*l3 + 11035.5*l4 + 21441.4453125*l5 + 46486.24755859375*l6 + 21441.4453125*l7 + 11035.5*l8 + 7128*l9 + 2304*l10;
			break;
	}

	return Yf_value;
}

// -------------------------------------------------------------------------------

static double JO_Xg_polynomial(double l, int degree)
{
	double Xg_value;
	double l2 = l*l;
	double plus = 1+l;
	double plus3 = plus * plus * plus;
	double l3, l4;

	switch(degree)
	{
		case 1:
			Xg_value = 2*l2/plus3;
			break;
		case 2:
			Xg_value = 0.2*l*(1 + 7*l + l2)/plus3;
			break;
		case 3:
			l3 = l2*l;
			l4 = l2*l2;
			Xg_value = 1.0/42*(1 + 18*l - 29*l2 + 18*l3 + l4)/plus3;
			break;
	}

	return Xg_value;
}

// -------------------------------------------------------------------------------

static double JO_Yg_polynomial(double l, int degree)
{
	double Yg_value;
	double l2 = l*l;
	double plus = 1+l;
	double plus3 = plus * plus * plus;
	double l3, l4;

	switch(degree)
	{
		case 2:
			Yg_value = 4.0/15*l*(2 + l + 2*l2)/plus3;
			break;
		case 3:
			l3 = l2*l;
			l4 = l2*l2;
			Yg_value = 2.0/375*(16 - 45*l + 58*l2 - 45*l3 + 16*l4)/plus3;
	}

	return Yg_value;
}

// -------------------------------------------------------------------------------

static void inverse_6x6(double* matrix)
{
    /* Only RPY_2B_R_matrix calls this routine, for a 6x6 block. */
    int matrix_dimension = 6;
    int IPIV[6] = {0};
    int LWORK = 36;
    double WORK[36] = {0.0};
    int INFO;

    dgetrf_(&matrix_dimension, &matrix_dimension, matrix, &matrix_dimension, IPIV, &INFO);
    dgetri_(&matrix_dimension, matrix, &matrix_dimension, IPIV, WORK, &LWORK, &INFO);

}

// -------------------------------------------------------------------------------

/* Periodic RPY from C.W.J. Beenakker, JCP 85, 1581 (1986), Eqs. (4)-(6).
 * Use lengths in units of L, xi*L = alpha and accumulate 6*pi*L*M (eta=1).
 * The unequal-radius rule on p. 1582 replaces a^2 by (ai^2+aj^2)/2 after
 * removing the common factor a. Blocks are packed as xx, yy, zz, xy, xz, yz.
 */
typedef struct {
	double kx, ky, kz, k2_over_3, projector[6];
} BeenakkerWave;

static void beenakker_waves(BeenakkerWave *waves, int n, double alpha)
{
	/* Omit k=0 (zero mean flow). Combine each +/- pair into one cosine.
	 * The weighted transverse projectors are shared by all bead pairs. */
	for (int x = 0; x <= n; ++x)
	for (int y = x == 0 ? 0 : -n; y <= n; ++y)
	for (int z = x == 0 && y == 0 ? 1 : -n; z <= n; ++z)
	{
		const double kx = 2*M_PI*x, ky = 2*M_PI*y, kz = 2*M_PI*z;
		const double k2 = kx*kx + ky*ky + kz*kz;
		const double u = k2 / (4*alpha*alpha);
		const double w = (12*M_PI/k2) * (1 + u + 2*u*u) * exp(-u);
		BeenakkerWave *wave = waves++;
		wave->kx = kx;
		wave->ky = ky;
		wave->kz = kz;
		wave->k2_over_3 = k2 / 3;
		wave->projector[0] = w * (1 - kx*kx/k2);
		wave->projector[1] = w * (1 - ky*ky/k2);
		wave->projector[2] = w * (1 - kz*kz/k2);
		wave->projector[3] = -w * kx*ky/k2;
		wave->projector[4] = -w * kx*kz/k2;
		wave->projector[5] = -w * ky*kz/k2;
	}
}

static void beenakker_real(double ai, double aj, double a2, double alpha,
                           double x, double y, double z, double *block)
{
	const double r2 = x*x + y*y + z*z;
	const double alpha2 = alpha*alpha;
	const double c = alpha / sqrt(M_PI);
	if (r2 == 0.0)
	{
		/* Eq. (4) for self. For coincident centers the free-space mobility
		 * is that of the larger sphere, with the same smooth Ewald part. */
		const double self = 1 / fmax(ai, aj) + c * (-6 + (40.0/3)*alpha2*a2);
		for (int k = 0; k < 3; ++k)
			block[k] += self;
		return;
	}

	const double r = sqrt(r2);
	const double t = alpha*r, u = t*t;
	const double e = c * exp(-u);
	/* For an overlapping image replace only the free-space kernel by the
	 * regularized RPY block. erfc(t)-1 = -erf(t) avoids subtracting poles. */
	const int overlap = r < ai + aj;
	const double h = (overlap ? -erf(t) : erfc(t)) / r;
	double g;
	if (overlap)
	{
		double free_space[6] = {0.0};
		RPY_Mij_block(ai, aj, x, y, z, free_space);
		for (int k = 0; k < 6; ++k)
			block[k] += 6*M_PI * free_space[k];
	}
	/* Taylor series for (e-erf(t)/(2*r))/r^2 near the origin. */
	if (overlap && u < 1e-3)
		g = c*alpha2 * (-2.0/3 + u*(2.0/5 + u*(-1.0/7 + u*(1.0/27 - u/132))));
	else
		g = (0.5*h + e) / r2;

	/* Eq. (5), grouped as A I + B r_hat r_hat. */
	const double A = 0.75*h + (3*u - 4.5)*e
	               + a2*(g + alpha2*e*(4*u*u - 20*u + 14));
	const double B = (0.75*h + (1.5 - 3*u)*e
	               + a2*(-3*g + alpha2*e*(-4*u*u + 16*u - 2))) / r2;
	block[0] += A + B*x*x;
	block[1] += A + B*y*y;
	block[2] += A + B*z*z;
	block[3] += B*x*y;
	block[4] += B*x*z;
	block[5] += B*y*z;
}

int RPY_Beenakker_M_matrix(const double *radii, const double *pointers,
                           double L, double alpha, int m, int n, int count, double *M)
{
	const size_t side = 2*(size_t)n + 1;
	if (side > SIZE_MAX / side / side / sizeof(BeenakkerWave))
		return -1;
	const size_t nwaves = (side*side*side - 1)/2;
	BeenakkerWave *waves = nwaves ? malloc(nwaves * sizeof(*waves)) : NULL;
	if (nwaves && !waves)
		return -1;
	beenakker_waves(waves, n, alpha);

	const size_t stride = 3*(size_t)count;
	const double scale = 1 / (6*M_PI*L);
	const int slot[3][3] = {{0,3,4}, {3,1,5}, {4,5,2}};
#ifdef _OPENMP
	int threads = omp_get_max_threads();
	if (threads > (count+1)/2)
		threads = (count+1)/2;
	if (threads < 1)
		threads = 1;
	#pragma omp parallel for schedule(static,1) num_threads(threads) if(threads > 1)
#endif
	for (int j = 0; j < count; ++j)
	{
		for (int i = j; i < count; ++i)
		{
			const double ai = radii[i]/L, aj = radii[j]/L;
			const double a2 = 0.5*(ai*ai + aj*aj);
			double x = 0, y = 0, z = 0;
			double block[6] = {0.0};
			if (i != j)
			{
				const size_t pair = (size_t)j * (2*count-j-1) / 2 + (i-j-1);
				const double *p = pointers + 3*pair;
				x = p[0]/L;
				y = p[1]/L;
				z = p[2]/L;
			}
			for (int mx = -m; mx <= m; ++mx)
			for (int my = -m; my <= m; ++my)
			for (int mz = -m; mz <= m; ++mz)
				beenakker_real(ai, aj, a2, alpha, x+mx, y+my, z+mz, block);

			for (size_t w = 0; w < nwaves; ++w)
			{
				const BeenakkerWave *wave = &waves[w];
				const double phase = wave->kx*x + wave->ky*y + wave->kz*z;
				const double weight = (1 - a2*wave->k2_over_3) * cos(phase);
				for (int k = 0; k < 6; ++k)
					block[k] += weight * wave->projector[k];
			}

			/* Cubic symmetry makes each self block isotropic. Each worker
			 * owns both transposed blocks and needs no matrix-sized scratch. */
			for (int u = 0; u < 3; ++u)
			for (int v = 0; v < 3; ++v)
			{
				const double value = i == j && u != v ? 0 : scale*block[slot[u][v]];
				M[(3*i+u)*stride + 3*j+v] = value;
				M[(3*j+v)*stride + 3*i+u] = value;
			}
		}
	}
	free(waves);
	return 0;
}

// -------------------------------------------------------------------------------

static inline int results_position(int i, int j, int N)
{
	int position = i + j*N;

	return position - j*(j+1)/2;
}

// -------------------------------------------------------------------------------
