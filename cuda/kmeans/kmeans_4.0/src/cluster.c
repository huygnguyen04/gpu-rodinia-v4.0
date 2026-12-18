/*****************************************************************************/
/* Cluster sweep: tries k from min_nclusters to max_nclusters               */
/*                                                                          */
/* Changes from original Rodinia:                                           */
/*   - Feature data allocated/transposed on GPU ONCE (not per k-value)      */
/*   - Cluster buffers allocated/freed per k-value                          */
/*   - Avoids redundant data transposition when sweeping k                  */
/*                                                                          */
/* Copyright (c) 2005 Northwestern University. All rights reserved.         */
/*****************************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <math.h>
#include <float.h>

#include "kmeans.h"

float min_rmse_ref = FLT_MAX;   /* reference min_rmse value */

/*---< cluster() >-----------------------------------------------------------*/
int cluster(int      npoints,          /* number of data points */
            int      nfeatures,        /* number of attributes for each point */
            float  **features,         /* array: [npoints][nfeatures] */
            int      min_nclusters,    /* range of min to max number of clusters */
            int      max_nclusters,
            float    threshold,        /* loop terminating factor */
            int     *best_nclusters,   /* out: number between min and max with lowest RMSE */
            float ***cluster_centres,  /* out: [best_nclusters][nfeatures] */
            float   *min_rmse,         /* out: minimum RMSE */
            int      isRMSE,           /* calculate RMSE */
            int      nloops            /* number of iteration for each number of clusters */
            )
{
    int    nclusters;
    int    index = 0;
    float  rmse; // change rmse to float
    int   *membership;
    float **tmp_cluster_centres;
    int    i;

    /* allocate memory for membership */
    membership = (int*) malloc(npoints * sizeof(int));

    /*
     * Allocate and transpose features on GPU ONCE.
     * This persists across the entire k-sweep, avoiding redundant
     * data transfers and transposition for each cluster count.
     */
    allocateFeatures(npoints, nfeatures, features);

    /* sweep k from min to max_nclusters to find the best number of clusters */
    for (nclusters = min_nclusters; nclusters <= max_nclusters; nclusters++)
    {
        if (nclusters > npoints) break;

        /* Allocate cluster-related GPU buffers for this k */
        allocateClusterBuffers(npoints, nfeatures, nclusters);

        /* iterate nloops times for each number of clusters */
        for (i = 0; i < nloops; i++)
        {
            tmp_cluster_centres = kmeans_clustering(features,
                                                    nfeatures,
                                                    npoints,
                                                    nclusters,
                                                    threshold,
                                                    membership);

            if (*cluster_centres) {
                free((*cluster_centres)[0]);
                free(*cluster_centres);
            }
            *cluster_centres = tmp_cluster_centres;

            /* find the number of clusters with the best RMSE */
            if (isRMSE)
            {
                rmse = rms_err(features,
                               nfeatures,
                               npoints,
                               tmp_cluster_centres,
                               nclusters);

                if (rmse < min_rmse_ref) {
                    min_rmse_ref = rmse;
                    *min_rmse = min_rmse_ref;
                    *best_nclusters = nclusters;
                    index = i;
                }
            }
        }

        /* Free cluster-related GPU buffers */
        deallocateClusterBuffers();
    }

    /* Free feature data from GPU (done with all k-values) */
    deallocateFeatures();

    free(membership);

    return index;
}
