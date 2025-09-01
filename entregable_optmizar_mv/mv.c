#include <immintrin.h>
#include <stdio.h>
#include <papi.h>
#include <sys/time.h>

#define N 10000
#define NUM_EVENTS 4
#define RED       "\033[1m\033[31m"
#define GREEN     "\033[1m\033[32m"
#define BLUE      "\033[1m\033[34m"
#define RST       "\033[0m"

typedef enum {
    TOTAL_CYCLES = 0,
    FP_OPS,
    FP_OPS_128,
    FP_OPS_256
} papi_event_t;

static inline double get_seconds(struct timeval t_ini, struct timeval t_end)
{
  return (t_end.tv_usec - t_ini.tv_usec) / 1E6 +
         (t_end.tv_sec - t_ini.tv_sec);
}

double getGFLOPS(long long *values, double time_seconds)
{
    long long total_fp_ops = values[FP_OPS] + 4*values[FP_OPS_128] 
                             + 8*values[FP_OPS_256];
    return (total_fp_ops / 1e9) / time_seconds;
}

/* Horizontal add */
static inline float hsum256_ps(__m256 v)
{
    __m128 sum = _mm256_castps256_ps128(v);    // [v0, v1, v2, v3] vector low
    __m128 high = _mm256_extractf128_ps(v, 1); // [v4, v5, v6, v7] vector high
    sum = _mm_add_ps(sum, high);               // [v0+v4, v1+v5, v2+v6, v3+v7]
    sum = _mm_hadd_ps(sum, sum);               // [v0+v1+v4+v5, v2+v3+v6+v7, ?, ?]
    sum = _mm_hadd_ps(sum, sum);               // [v0..v7 = total, ?, ?, ?]

    return _mm_cvtss_f32(sum); // total
}

int main()
{
    // Timestamp variables */
    struct timeval  ti, tf;
    double time = 0;
    // y[N] = A[N][N] * x[N]
    float *A = NULL, *x = NULL, *y = NULL;

    // Allocate 64-byte aligned memory
    posix_memalign((void*)&A, 32, sizeof(float) * N * N); // Matrix A (N x N)
    posix_memalign((void*)&x, 32, sizeof(float) * N);     // Vector x (length N)
    posix_memalign((void*)&y, 32, sizeof(float) * N);     // Vector y (length N)

    // Initialize matrix A and vectors x, y
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            A[i * N + j] = j;
        }
        x[i] = i;
        y[i] = 0;
    }

    // Init PAPI
    int retval = PAPI_library_init(PAPI_VER_CURRENT);
    if (retval != (PAPI_VER_CURRENT)) {
        fprintf(stderr, "Error initializing PAPI! %s\n", PAPI_strerror(retval));
        free(A); free(x); free(y);
        return 1;
    }

    // Init eventset
    int eventset = PAPI_NULL;
    retval = PAPI_create_eventset(&eventset);
    if (retval != PAPI_OK) {
        fprintf(stderr, "Error creating eventset! %s\n", PAPI_strerror(retval));
        free(A); free(x); free(y);
        PAPI_shutdown();
        return 1;
    }
    
    // create PAPI events using CPU native counters
    int cycles, flops, flops_128, flops_256;
    PAPI_event_name_to_code("perf::PERF_COUNT_HW_CPU_CYCLES", &cycles);
    PAPI_event_name_to_code("FP_ARITH_INST_RETIRED:SCALAR_SINGLE", &flops);
    PAPI_event_name_to_code("FP_ARITH_INST_RETIRED:128B_PACKED_SINGLE", &flops_128);
    PAPI_event_name_to_code("FP_ARITH_INST_RETIRED:256B_PACKED_SINGLE", &flops_256);

    // Create events
    int events[NUM_EVENTS] = {
        cycles,     // Total cycles
        flops,      // Floating point operations 
        flops_128,  // Floating point operations avx
        flops_256   // Floating point operations avx2
    };
    long long values[NUM_EVENTS];
    for (int i = 0; i < NUM_EVENTS; i++) {
        retval = PAPI_add_event(eventset, events[i]);
        if (retval != PAPI_OK) {
            fprintf(stderr, "Error adding event number %d! %s\n", 
                    i, PAPI_strerror(retval));
            free(A); free(x); free(y);
            PAPI_cleanup_eventset(eventset);
            PAPI_destroy_eventset(&eventset);
            PAPI_shutdown();
            return 1;
        }
    }

    PAPI_start(eventset);
    
    // Start measuring time
    gettimeofday(&ti, NULL);

    // Kernel to be measure
    // Perform matrix-vector multiplication y = A * x, repeated 100 times
    for (int t = 0; t < 100; ++t)
    for (int i = 0; i < N; ++i) {
        #ifdef START
        y[i] = 0;
        for (int j = 0; j < N; ++j) {
            y[i] += A[i * N + j] * x[j];
        }
        #elif defined(MANUAL_UNROLL)
        __m256 y_vec = _mm256_setzero_ps();
        for (int j = 0; j <= N-80; j += 80) { // Unroll 16 times
            __m256 a_vec1 = _mm256_load_ps(&A[i*N + j]);
            __m256 x_vec1 = _mm256_load_ps(&x[j]);
            y_vec = _mm256_fmadd_ps(a_vec1, x_vec1, y_vec); // FMA 
            
            __m256 a_vec2 = _mm256_load_ps(&A[i*N + j + 8]);
            __m256 x_vec2 = _mm256_load_ps(&x[j + 8]);
            y_vec = _mm256_fmadd_ps(a_vec2, x_vec2, y_vec); // FMA 
            
            __m256 a_vec3 = _mm256_load_ps(&A[i*N + j + 16]);
            __m256 x_vec3 = _mm256_load_ps(&x[j + 16]);
            y_vec = _mm256_fmadd_ps(a_vec3, x_vec3, y_vec); // FMA 

            __m256 a_vec4 = _mm256_load_ps(&A[i*N + j + 24]);
            __m256 x_vec4 = _mm256_load_ps(&x[j + 24]);
            y_vec = _mm256_fmadd_ps(a_vec4, x_vec4, y_vec); // FMA 
                                                        
            __m256 a_vec5 = _mm256_load_ps(&A[i*N + j + 32]);
            __m256 x_vec5 = _mm256_load_ps(&x[j + 32]);
            y_vec = _mm256_fmadd_ps(a_vec5, x_vec5, y_vec); // FMA 
            
            __m256 a_vec6 = _mm256_load_ps(&A[i*N + j + 40]);
            __m256 x_vec6 = _mm256_load_ps(&x[j+ 40]);
            y_vec = _mm256_fmadd_ps(a_vec6, x_vec6, y_vec); // FMA 
            
            __m256 a_vec7 = _mm256_load_ps(&A[i*N + j + 48]);
            __m256 x_vec7 = _mm256_load_ps(&x[j + 48]);
            y_vec = _mm256_fmadd_ps(a_vec7, x_vec7, y_vec); // FMA 

            __m256 a_vec8 = _mm256_load_ps(&A[i*N + j + 56]);
            __m256 x_vec8 = _mm256_load_ps(&x[j + 56]);
            y_vec = _mm256_fmadd_ps(a_vec8, x_vec8, y_vec); // FMA 

            __m256 a_vec9 = _mm256_load_ps(&A[i*N + j + 64]);
            __m256 x_vec9 = _mm256_load_ps(&x[j + 64]);
            y_vec = _mm256_fmadd_ps(a_vec9, x_vec9, y_vec); // FMA 

            __m256 a_vec10 = _mm256_load_ps(&A[i*N + j + 72]);
            __m256 x_vec10 = _mm256_load_ps(&x[j + 72]);
            y_vec = _mm256_fmadd_ps(a_vec10, x_vec10, y_vec); // FMA 
        }
        #else
        __m256 y_vec = _mm256_setzero_ps();
        for (int j = 0; j <= N - 8; j += 8) {
//            if (j + 16 <= N) { // Prefetch
//                _mm_prefetch(&A[i*N + j + 16], _MM_HINT_T0);
//                _mm_prefetch(&x[j + 16], _MM_HINT_T0);
//            }
            __m256 a_vec = _mm256_load_ps(&A[i*N + j]);
            __m256 x_vec = _mm256_load_ps(&x[j]);
            y_vec = _mm256_fmadd_ps(a_vec, x_vec, y_vec); // y[i]+=A[i*N+j]*x[j]
        }
        #endif
        #ifdef START
        // Nothing
        #else // horizontal add
//        float sum_array[8];
//        _mm256_store_ps(sum_array, y_vec);
//        y[i] = 0;
//        for (int k = 0; k < 8; ++k)
//            y[i] += sum_array[k];
        y[i] = hsum256_ps(y_vec);
        #endif
    }

    // End measuring time
    gettimeofday(&tf, NULL);
    
    // END kernel
    PAPI_stop(eventset, values);
    PAPI_cleanup_eventset(eventset);
    PAPI_destroy_eventset(&eventset);

    time = get_seconds(ti,tf);

    printf("y[40] = %f\n", y[40]);
    printf("y[41] = %f\n", y[41]);
    printf("y[42] = %f\n", y[42]);
    printf("y[43] = %f\n", y[43]);
    printf("y[44] = %f\n", y[44]);
    printf("y[45] = %f\n", y[45]);
    printf("y[46] = %f\n", y[46]);
    printf("y[47] = %f\n", y[47]);
    printf("y[48] = %f\n\n", y[48]);

    printf(
        "Total cycles: %lld\n"
        "Floating point scalar operations: %lld\n"
        "Floating point vectorial 128 operations: %lld\n"
        "Floating point vectorial 256 operations: %lld\n"
        "Time: "BLUE"%lf"RST" s\n"
        "Perf: "BLUE"%lf"RST" GFLOPS\n",
        values[TOTAL_CYCLES], 
        values[FP_OPS], 
        values[FP_OPS_128],
        values[FP_OPS_256],
        time,
        getGFLOPS(values, time) 
    );

    return 0;
}