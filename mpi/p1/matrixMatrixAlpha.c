#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

void printMatrix(float *m, int rows, int columns)
{
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < columns; j++)
        {
            if (!j)
            {
                printf("[ %9.2f", m[j + i*columns]);
            }
            else if (j != columns-1)
            {
                printf(" %9.2f ", m[j + i*columns]);
            }
            else
            {
                printf(" %9.2f ]\n", m[j + i*columns]);
            }
        }
    }
    puts("");
}

void fillMatrixRandom(float *matrix, int rows, int columns, float min, float max)
{
    int i, j;

    for (i = 0; i < rows; i++) // rows 
        for (j = 0; j < columns; j++) // columns
            matrix[i*columns + j] = min + ((float)rand() / RAND_MAX) * (max - min);
}

/* A[m][k]
   B[k][n] 
   A*B = C[m][n] */
void matrixMatrixAlpha(float alpha, float *A, float *B, float *C, int m, int k, int n)
{
    int i, j, l;
    float acc;

    for (i = 0; i < m; i++) // C rows
    {
        for (j = 0; j < n; j++) // C columns
        {
            acc = 0;
            for (l = 0; l < k; l++)
            {
                acc += alpha * A[i * k+l] * B[l * n+j];
            }
            C[i*n + j] = acc;
        }
    }
}

int main(int argc, char *argv[])
{
    /*
         A  *  B  =  C
        m*k * k*n = m*n

        m = num of A and C rows
        k = num of B and C columns
    */
    int m, k, n, test, rank, nProcs;
    float alpha;
    
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nProcs);

    // argv = { name m k n alpha test } len = 6
    if(!rank) // process 0
    {
        if(argc == 6)
        {
            m = atoi(argv[1]);
            k = atoi(argv[2]);
            n = atoi(argv[3]);
            alpha = atof(argv[4]);
            test = atoi(argv[5]);   
        } 
        else 
        {
            printf("INVALID NUM OF ARGUMENTS\n"
                   "args: m(int) k(int) n(int) alpha(float) test(0\1)\n"
                   "matrix A[m][k]\n"
                   "matrix B[k][n]\n"
                   "matrix C[m][n] = AxB\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
            return 1;
        }

        if((m <= 0) || (k <= 0) || (n <= 0) || (m < nProcs))
        {
            printf("Invalid size\n");
            MPI_Finalize();
            return 0;
        }
    }

    // Process 0 send the values of m, k, n, and alpha to all processes
    // Array to broadcast m, k, n and alpha
    float *msgArgs = malloc(4 * sizeof(float));

    // Only process 0 initialize the values  
    if (rank == 0) 
    {
        msgArgs[0] = (float)m;
        msgArgs[1] = (float)k;
        msgArgs[2] = (float)n;
        msgArgs[3] = alpha;
    }

    // Only one msg more efficient than 4 msgs
    MPI_Bcast(msgArgs, 4, MPI_FLOAT, 0, MPI_COMM_WORLD);

    if (rank != 0)
    {
        m = (int)msgArgs[0];
        k = (int)msgArgs[1];
        n = (int)msgArgs[2];
        alpha = msgArgs[3];
    }

    free(msgArgs);

    // Matrix A B and C
    float *A, *B, *C;

    // everything has B, exploit the locality
    B = malloc(k * n * sizeof(float));

    if (!rank) // process 0 inicialice A and B
    {
        srand(time(NULL)); // start seed

        A = malloc(m * k * sizeof(float));
        C = malloc(m * n * sizeof(float));
        
        fillMatrixRandom(A, m, k, 0, 100);
        fillMatrixRandom(B, k, n, 0, 100);
        
        printf("A: %dx%d\n", m, k);
        printMatrix(A, m, k);
        printf("B: %dx%d\n", k, n);
        printMatrix(B, k, n);

        if (test)
        {
            float *T = malloc(m * n * sizeof(float));

            matrixMatrixAlpha(alpha, A, B, T, m, k, n);
            
            printf("expected C: %dx%d\n", m, n);
            printMatrix(T, m, n);
            free(T);
        }
    }

    // Calculate the number of rows each process will handle
    int rowsProc = m / nProcs;
    int remainder = m % nProcs;
      
    int *sendCounts = malloc(nProcs * sizeof(int));
    int *sendDispls = malloc(nProcs * sizeof(int));
    int *recvCounts = malloc(nProcs * sizeof(int));
    int *recvDispls = malloc(nProcs * sizeof(int));

    for (int i = 0; i < nProcs; i++)
    {
        // k = columns of A[m][k]
        sendCounts[i] = (i < remainder) ? (rowsProc + 1) * k : rowsProc * k;
        // offset for each process 
        sendDispls[i] = (i == 0) ? 0 : sendDispls[i - 1] + sendCounts[i - 1];
        // n = columns of C[n][m]
        recvCounts[i] = (i < remainder) ? (rowsProc + 1) * n : rowsProc * n;
        // offset for each process
        recvDispls[i] = (i == 0) ? 0 : recvDispls[i - 1] + recvCounts[i - 1];
    }
    
    // A[m][k]
    float *localA = malloc(sendCounts[rank] * sizeof(float));
    float *localC = malloc(recvCounts[rank] * sizeof(float));

    // Distribute the matrix A to other processes
    MPI_Scatterv(A, sendCounts, sendDispls, MPI_FLOAT, localA, sendCounts[rank],
             MPI_FLOAT, 0, MPI_COMM_WORLD);
    
    if (test && !rank)
    {
        printf("sendCounts: ");
        for (int i = 0; i < nProcs; i++) printf("%d ", sendCounts[i]);
        printf("\nsendDispls: ");
        for (int i = 0; i < nProcs; i++) printf("%d ", sendDispls[i]);
        printf("\nrecvCounts: ");
        for (int i = 0; i < nProcs; i++) printf("%d ", recvCounts[i]);
        printf("\nrecvDispls: ");
        for (int i = 0; i < nProcs; i++) printf("%d ", recvDispls[i]);
        printf("\n\n");
    }

    // Send B matrix to other processes
    MPI_Bcast(B, k*n, MPI_FLOAT, 0, MPI_COMM_WORLD);

    // do the multiplication
    matrixMatrixAlpha(alpha, localA, B, localC, sendCounts[rank] / k, k, n);

    // Gather the results in process 0
    MPI_Gatherv(localC, recvCounts[rank], MPI_FLOAT, C, recvCounts, 
            recvDispls, MPI_FLOAT, 0, MPI_COMM_WORLD);

    if (!rank)
    {
        printf("result C: %dx%d\n", m, n); 
        printMatrix(C, m, n);

        free(A);
        free(C);
    }

    free(B);
    free(localA);
    free(localC);
    free(recvCounts);
    free(recvDispls);
    free(sendCounts);
    free(sendDispls);

    MPI_Finalize();
    return 0;
}