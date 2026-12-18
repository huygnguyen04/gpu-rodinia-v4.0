/*****************************************************************************/
/* K-Means Header - Optimized Version                                       */
/*                                                                          */
/* Copyright (c) 2005 Northwestern University. All rights reserved.         */
/*****************************************************************************/

#ifndef _H_FUZZY_KMEANS
#define _H_FUZZY_KMEANS

#ifndef FLT_MAX
#define FLT_MAX 3.40282347e+38
#endif

/* rmse.c */
float   euclid_dist_2        (float*, float*, int);
int     find_nearest_point   (float*, int, float**, int);
float   rms_err(float**, int, int, float**, int);

/* cluster.c */
int     cluster(int, int, float**, int, int, float, int*, float***, float*, int, int);

/* kmeans_clustering.c */
float **kmeans_clustering(float**, int, int, int, float, int*);

/* kmeans_cuda.cu (extern "C" functions) */

/* Feature data: allocate once, transpose to column-major on GPU */
void    allocateFeatures(int npoints, int nfeatures, float **features);
void    deallocateFeatures(void);

/* Cluster buffers: allocate/free per k-value in the sweep */
void    allocateClusterBuffers(int npoints, int nfeatures, int nclusters);
void    deallocateClusterBuffers(void);

/* Iteration control:
 *   uploadClusters     - copy initial centers to GPU (once before loop)
 *   kmeansCudaIteration - one full iteration on GPU, returns delta
 *   downloadResults    - copy final centers/membership to host (once after loop)
 */
void    uploadClusters(float **clusters, int nfeatures, int nclusters);
int     kmeansCudaIteration(int nfeatures, int npoints, int nclusters);
void    downloadResults(float **clusters, int *membership,
                        int nfeatures, int npoints, int nclusters);

#endif
