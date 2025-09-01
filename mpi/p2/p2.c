#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <unistd.h>
#include <string.h>

#define UNUSED(expr) do { (void)(expr); } while (0)

int processInputs(int *m, int *k, int *n, float *alpha, int *test, 
                   char **argv, int argc)
{   // argv = { name m k n alpha test } len = 6
    if(argc == 6)
    {
        *m = atoi(argv[1]);
        *k = atoi(argv[2]);
        *n = atoi(argv[3]);
        *alpha = atof(argv[4]);
        *test = atoi(argv[5]);   
    } 
    else 
    {
        printf("INVALID NUM OF ARGUMENTS\n"
               "args: m(int) k(int) n(int) alpha(float) test(int)\n"
               "matrix A[m][k]\n"
               "matrix B[k][n]\n"
               "matrix C[m][n] = AxB\n");
        return 1;
    }

    if((*m <= 0) || (*k <= 0) || (*n <= 0))
    {
        printf("Invalid size\n");
        return 1;
    }

    return 0;
}

void testInitValues(int m, int k, int n, float alpha)
{
    int rank; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int numprocs; MPI_Comm_size(MPI_COMM_WORLD, &numprocs);

    for (int i = 0; i < numprocs; i++)
    {
        if (rank == i) {
            printf("Rank %d: m = %d, k = %d, n = %d, alpha = %f\n",
                 rank, m, k, n, alpha);
        }
        MPI_Barrier(MPI_COMM_WORLD);
        usleep(50);
    }
}

void printMatrix(float *m, int rows, int columns)
{
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < columns; j++)
        {
            if (!j)
                printf("[ %9.2f", m[j + i*columns]);
            else if (j != columns-1)
                printf(" %9.2f ", m[j + i*columns]);
            else
                printf(" %9.2f ]\n", m[j + i*columns]);

            if (columns == 1)
                printf(" ]\n");
        }
    }
    printf("\n");
}

void testSubmatrix(float *m , int rows, int cols, const char *msg, const char *name)
{
    int rank; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int numprocs; MPI_Comm_size(MPI_COMM_WORLD, &numprocs);

    for (int i = 0; i < numprocs; i++)
    {
        if (rank == i) {
            printf("Rank %d %s %s [%d][%d]:\n", rank, msg, name, rows, cols);        
            printMatrix(m, rows, cols);
        }
        MPI_Barrier(MPI_COMM_WORLD);
        usleep(50);
    }
}

void broadcastInitData(int *m, int *k, int *n, float *alpha, int *test)
{
    int rank; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    
    // All p calculate sizes
    int size_int, size_float, packed_size;
    MPI_Pack_size(4, MPI_INT, MPI_COMM_WORLD, &size_int); // m k n test
    MPI_Pack_size(1, MPI_FLOAT, MPI_COMM_WORLD, &size_float); // alpha
    packed_size = size_int + size_float;

    // Temp buffer
    char *packed_buffer = malloc(packed_size);
    int  pos = 0;
    
    // P0 pack the data into buffer
    if (rank == 0) 
    {
        MPI_Pack(m, 1, MPI_INT, packed_buffer, packed_size, &pos, 
            MPI_COMM_WORLD);
        MPI_Pack(k, 1, MPI_INT, packed_buffer, packed_size, &pos, 
            MPI_COMM_WORLD);
        MPI_Pack(n, 1, MPI_INT, packed_buffer, packed_size, &pos, 
            MPI_COMM_WORLD);
        MPI_Pack(test, 1, MPI_INT, packed_buffer, packed_size, &pos, 
            MPI_COMM_WORLD);
        MPI_Pack(alpha, 1, MPI_FLOAT, packed_buffer, packed_size, &pos, 
            MPI_COMM_WORLD);
    }

    // Send packed buffer
    MPI_Bcast(packed_buffer, packed_size, MPI_PACKED, 0, MPI_COMM_WORLD);

    // Other ranks unpack it
    if (rank != 0)
    {
        pos = 0;
        MPI_Unpack(packed_buffer, packed_size, &pos, m, 1, MPI_INT, 
            MPI_COMM_WORLD);
        MPI_Unpack(packed_buffer, packed_size, &pos, k, 1, MPI_INT, 
            MPI_COMM_WORLD);
        MPI_Unpack(packed_buffer, packed_size, &pos, n, 1, MPI_INT, 
            MPI_COMM_WORLD);
        MPI_Unpack(packed_buffer, packed_size, &pos, test, 1, MPI_INT, 
            MPI_COMM_WORLD);
        MPI_Unpack(packed_buffer, packed_size, &pos, alpha, 1, MPI_FLOAT, 
            MPI_COMM_WORLD); 
    }
    
    free(packed_buffer);
    
    if (*test == 2) { testInitValues(*m, *k, *n, *alpha); }
}

void matrixMatrixAlpha(float alpha, float *A, float *B, float *C, int m, int k, int n)
{
    for (int i = 0; i < m; ++i) { // C rows
        for (int j = 0; j < n; ++j) { // C columns
            for (int l = 0; l < k; ++l) {
                C[i*n + j] += alpha * A[i*k + l] * B[l*n + j];
            }
        }
    }
}

void fillMatrixRandom(float *matrix, int rows, int columns, float min, float max)
{
    for (int i = 0; i < rows; i++) { // rows 
        for (int j = 0; j < columns; j++) { // columns
            matrix[i*columns + j] = min + ((float)rand() / RAND_MAX) * (max - min);
        }
    }
}

int initGlobalMatrix(float **A, float **B, float **C, int m, int k, int n)
{
    srand(time(NULL)); // start seed

    *A = calloc(m * k, sizeof(float));
    if (*A == NULL)
        return -1;
    
    *B = calloc(k * n, sizeof(float));
    if (*B == NULL) {
        free(*A);
        return -1;
    }

    *C = calloc(m * n, sizeof(float));
    if (*C == NULL) {
        free(*A);
        free(*B);
        return -1;
    }
 
    fillMatrixRandom(*A, m, k, 0, 100);
    fillMatrixRandom(*B, k, n, 0, 100);
    memset(*C, 0, m * n);
    
    printf("A[%d][%d]:\n", m, k);
    printMatrix(*A, m, k);
    printf("B[%d][%d]:\n", k, n);
    printMatrix(*B, k, n);
 
    return 0;
}

int testExpectedC(float *A, float *B, int m, int k, int n, int alpha)
{
    float *T = calloc(m * n, sizeof(float));
    
    if (T == NULL)
        return -1;

    memset(T, 0, m * n);
    
    matrixMatrixAlpha(alpha, A, B, T, m, k, n);
    
    printf("expected C[%d][%d]:\n", m, n);
    printMatrix(T, m, n);

    free(T);

    return 0;
}

int initLocalMatrix(float **loc_A, float **loc_B, float **loc_C, 
                    int sub_m, int sub_k, int sub_n)
{
    *loc_A = calloc(sub_m * sub_k, sizeof(float));
    if (*loc_A == NULL)
        return -1;
    
    *loc_B = calloc(sub_k * sub_n, sizeof(float));
    if (*loc_B == NULL) {
        free(*loc_A);
        return -1;
    }

    *loc_C = calloc(sub_m * sub_n, sizeof(float));
    if (*loc_C == NULL) {
        free(*loc_A);
        free(*loc_B);
        return -1;
    }
    
    // Initialize localC to zero
    memset(*loc_C, 0, sub_m * sub_n * sizeof(float));
    
    return 0;
}

void send_submatrix(float *glo_M, int rows, int cols, int procs_per_side,
            int id, float *loc_M, int sub_rows, int sub_cols)
{
    UNUSED(rows);
    int numprocs; MPI_Comm_size(MPI_COMM_WORLD, &numprocs);

    MPI_Datatype submatrix;

    MPI_Type_vector(sub_rows, sub_cols, cols, MPI_FLOAT, &submatrix);
    MPI_Type_commit(&submatrix);

    // P0 copy local submatrix
    for (int i = 0; i < sub_rows; ++i) {
        for (int j = 0; j < sub_cols; ++j) {
            loc_M[i*sub_cols + j] = glo_M[i*cols + j];
        }
    }
    
    // P0 send local submatrix to other
    for (int i = 1; i < numprocs; ++i)
    {
        int proc_row = i / procs_per_side;
        int proc_col = i % procs_per_side;

        float *ptr = &glo_M[(proc_col * sub_cols) + proc_row * sub_rows * cols];

        MPI_Send(ptr, 1, submatrix, i, id, MPI_COMM_WORLD);
    }

    MPI_Type_free(&submatrix);
}

void recv_submatrix(float *glo_M, int rows, int cols, int procs_per_side, 
            int id, float *loc_M, int sub_rows, int sub_cols)
{
    UNUSED(rows);
    int numprocs; MPI_Comm_size(MPI_COMM_WORLD, &numprocs);
    
    MPI_Datatype submatrix;

    MPI_Type_vector(sub_rows, sub_cols, cols, MPI_FLOAT, &submatrix);
    MPI_Type_commit(&submatrix);
    
    // P0 copy local submatrix
    for (int i = 0; i < sub_rows; ++i) {
        for (int j = 0; j < sub_cols; ++j) {
            glo_M[i*cols + j] = loc_M[i*sub_cols + j];
        }
    }

    // P0 recv other local submatrix
    for (int i = 1; i < numprocs; ++i)
    {
        int proc_row = i / procs_per_side;
        int proc_col = i % procs_per_side;
        
        float *ptr = &glo_M[(proc_col * sub_cols) + proc_row * sub_rows * cols];
        
        MPI_Recv(ptr, sub_rows * sub_cols, submatrix, i, id, MPI_COMM_WORLD, 
            MPI_STATUS_IGNORE);
    }
    
    MPI_Type_free(&submatrix);
}

int SUMMA(int procs_per_side, int alpha, int sub_m, int sub_k, int sub_n,
          float *loc_A, float *loc_B, float *loc_C)
{
    int rank; MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    MPI_Comm row_comm, col_comm;
    int proc_row, proc_col;

    #ifdef USE_CART_TOPOLOGY
    // Create a 2D cartesian grid
    int dims[2] = {procs_per_side, procs_per_side};
    int periods[2] = {0, 0}; // No wrap-around
    MPI_Comm cart_comm;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &cart_comm);

    int coords[2];
    MPI_Cart_coords(cart_comm, rank, 2, coords);
    proc_row = coords[0];
    proc_col = coords[1];

    // Subcommunicators for rows and columns
    int remain_dims[2];

    remain_dims[0] = 0; remain_dims[1] = 1;
    MPI_Cart_sub(cart_comm, remain_dims, &row_comm);

    remain_dims[0] = 1; remain_dims[1] = 0;
    MPI_Cart_sub(cart_comm, remain_dims, &col_comm);

    #else
    // Calculate process coordinates in a 2D [sqrt_np][sqrt_np] grid
    proc_row = rank / procs_per_side;
    proc_col = rank % procs_per_side;
    
    // Create new COMMs
    MPI_Comm_split(MPI_COMM_WORLD, proc_row, proc_col, &row_comm);
    MPI_Comm_split(MPI_COMM_WORLD, proc_col, proc_row, &col_comm);

    #endif
    
    // Allocate temp buffers to receive broadcasted blocks
    float* tempA = calloc(sub_m * sub_k, sizeof(float));

    if (tempA == NULL)
        return 1;
    
    float* tempB = calloc(sub_k * sub_n, sizeof(float));

    if (tempB == NULL) {
        free(tempA);
        return 1;
    }

    // SUMMA ALG
    for (int j = 0; j < procs_per_side; ++j)
    {
        if (proc_col == j) {
            memcpy(tempA, loc_A, sub_m * sub_k * sizeof(float));
        }
    
        if (proc_row == j) {
            memcpy(tempB, loc_B, sub_k * sub_n * sizeof(float));
        }

        // Broadcast A block from process in column j to the whole row
        MPI_Bcast(tempA, sub_m * sub_k, MPI_FLOAT, j, row_comm);

        // Broadcast B block from process in row j to the whole column
        MPI_Bcast(tempB, sub_k * sub_n, MPI_FLOAT, j, col_comm);

        matrixMatrixAlpha(alpha, tempA, tempB, loc_C, sub_m, sub_k, sub_n);
    }
    
    MPI_Comm_free(&row_comm);
    MPI_Comm_free(&col_comm);
    
    #ifdef USE_CART_TOPOLOGY
    MPI_Comm_free(&cart_comm);
    #endif

    return 0;
}

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int rank, numprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &numprocs);
    
    // A[m][k] x B[k][n] = c[m][n]
    int m, k, n, test, procs_per_side; float alpha;

    // 2D GRID
    procs_per_side = sqrt(numprocs);

    if (procs_per_side * procs_per_side != numprocs) {
        if (rank == 0)
            printf("Error: number of processes must be a perfect square.\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    
    // P0 process input arguments
    if(rank == 0) { 
        if (processInputs(&m, &k, &n, &alpha, &test, argv, argc) != 0)
            MPI_Abort(MPI_COMM_WORLD, 1);
    }

    broadcastInitData(&m, &k, &n, &alpha, &test);

    // Submatrix subA[sub_m][sub_k] subB[sub_k][sub_m] subC[sub_m][sub_n]
    int sub_m = m / procs_per_side; 
    int sub_k = k / procs_per_side;
    int sub_n = n / procs_per_side;

    if ((m % procs_per_side) || (k % procs_per_side) || (n % procs_per_side)) {
        if (rank == 0) {
            printf("ERROR: m, k, n (%d, %d, %d) must be divisible by sqrt"
                "(numprocs) = %d\n", m, k, n, procs_per_side);
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // Global matrix A B and C
    float *glo_A, *glo_B, *glo_C;

    // Local matrix A B and C
    float *loc_A, *loc_B, *loc_C;

    // Only p0 initializes A B and C
    if (rank == 0) {
        if (initGlobalMatrix(&glo_A, &glo_B, &glo_C, m, k, n)) {
            if (rank == 0)
                printf("I don't have enough memory to initialize global");
            //MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    // Initialize local A B and C
    if (initLocalMatrix(&loc_A, &loc_B, &loc_C, sub_m, sub_k, sub_n)) {
        if (rank == 0)
            printf("I don't have enough memory to initialize local");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // Send submatrix A and B 0 -> ALL
    if (rank == 0)
    {
        send_submatrix(glo_A, m, k, procs_per_side, 1234, loc_A, sub_m, sub_k);
        send_submatrix(glo_B, k, n, procs_per_side, 4321, loc_B, sub_k, sub_n);
    }
    else
    {
        MPI_Recv(loc_A, sub_m * sub_k, MPI_FLOAT, 0, 1234, MPI_COMM_WORLD, 
            MPI_STATUS_IGNORE);
        MPI_Recv(loc_B, sub_k * sub_n, MPI_FLOAT, 0, 4321, MPI_COMM_WORLD, 
            MPI_STATUS_IGNORE);
    }
    
    if (test == 3) {
        testSubmatrix(loc_A, sub_m, sub_k, "recv", "loc_A");
        testSubmatrix(loc_B, sub_k, sub_n, "recv", "loc_B");
    }

    // SUMMA ALG
    if (SUMMA(procs_per_side, alpha, sub_m, sub_k, sub_n, loc_A, loc_B, loc_C)) 
    {
        if (rank == 0) {
            printf("I don't have enough memory to initialize SUMMA buffers\n");
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // Recv C result, ALL -> 0
    if (rank == 0)
    {
        recv_submatrix(glo_C, m, n, procs_per_side, 4444, loc_C, sub_m, sub_n);
    }
    else
    {
        MPI_Send(loc_C, sub_m * sub_n, MPI_FLOAT, 0, 4444, MPI_COMM_WORLD);
    }

    if (test == 3) {
        testSubmatrix(loc_C, sub_m, sub_n, "send", "loc_C");
    }
    
    if (rank == 0)
    {
        if (test) {
            if (testExpectedC(glo_A, glo_B, m, k, n, alpha)) {
                printf("I don't have enough memory to initialize test matrix\n");
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        }

        printf("result C[%d][%d]:\n", m, n); 
        printMatrix(glo_C, m, n);
        
        free(glo_A);
        free(glo_B);
        free(glo_C);
    }

    free(loc_A);
    free(loc_B);
    free(loc_C);

    MPI_Finalize();
    
    return 0;
}