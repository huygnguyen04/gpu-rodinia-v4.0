/*****************************************************************************/
/* Optimized K-Means Clustering - Convergence Loop                          */
/*                                                                          */
/* Changes from original Rodinia:                                           */
/*   - No CPU-side reduction loop (GPU handles everything)                  */
/*   - Uses uploadClusters() -> kmeansCudaIteration() -> downloadResults()  */
/*   - Clusters stay on device between iterations (no redundant copies)     */
/*   - Only delta is transferred per iteration for convergence check        */
/*   - No dummy new_centers/new_centers_len arrays needed                   */
/*                                                                          */
/* Copyright (c) 2005 Northwestern University. All rights reserved.         */
/*****************************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <float.h>
#include <math.h>

#include "kmeans.h"

#define RANDOM_MAX 2147483647

/*----< kmeans_clustering() >---------------------------------------------*/
float** kmeans_clustering(float **feature,    /* in: [npoints][nfeatures] */
                          int     nfeatures,
                          int     npoints,
                          int     nclusters,
                          float   threshold,
                          int    *membership) /* out: [npoints] */
{
    int      i, j, n = 0;
    int      loop = 0, temp;
    int      delta;
    float  **clusters;   /* out: [nclusters][nfeatures] */

    int     *initial;
    int      initial_points;
    int      c = 0;

    /* nclusters should never be > npoints */
    if (nclusters > npoints)
        nclusters = npoints;

    /* allocate space for returning variable clusters[] */
    clusters    = (float**) malloc(nclusters *             sizeof(float*));
    clusters[0] = (float*)  malloc(nclusters * nfeatures * sizeof(float));
    for (i = 1; i < nclusters; i++)
        clusters[i] = clusters[i-1] + nfeatures;

    /* initialize cluster centers (same selection as original Rodinia) */
    initial = (int *) malloc(npoints * sizeof(int));
    for (i = 0; i < npoints; i++)
        initial[i] = i;
    initial_points = npoints;

    for (i = 0; i < nclusters && initial_points >= 0; i++) {
        for (j = 0; j < nfeatures; j++)
            clusters[i][j] = feature[initial[n]][j];

        temp = initial[n];
        initial[n] = initial[initial_points-1];
        initial[initial_points-1] = temp;
        initial_points--;
        n++;
    }
    free(initial);

    /* initialize membership to -1 for all */
    for (i = 0; i < npoints; i++)
        membership[i] = -1;

    /* Upload initial cluster centers to GPU (one-time transfer) */
    uploadClusters(clusters, nfeatures, nclusters);

    /* ---- Iterate until convergence ---- */
    do {
        /*
         * kmeansCudaIteration() performs the full iteration on the GPU:
         *   1. Zeros accumulation buffers
         *   2. Assignment: find nearest cluster (shared memory + register cached)
         *   3. Update: atomic accumulation of feature sums
         *   4. Divide: compute new centroids
         *
         * Clusters stay on device -- only delta is copied back.
         * Returns: number of membership changes (delta)
         */
        delta = kmeansCudaIteration(nfeatures, npoints, nclusters);

        c++;
    /* Same stopping rule as Rodinia 3.1 (kept identical for a fair
     * legacy-vs-modern comparison): delta is an integer COUNT of points
     * that changed cluster, so the default threshold 0.001 means "iterate
     * until no point moves" (or 500 iterations), not a fraction of n. */
    } while ((delta > threshold) && (loop++ < 500));

    printf("iterated %d times\n", c);

    /* Download final clusters and membership from GPU (one-time transfer) */
    downloadResults(clusters, membership, nfeatures, npoints, nclusters);

    return clusters;
}
