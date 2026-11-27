/*
 * Minimal LAPACK stubs for CoinUtils dense factorization.
 * CLP's dual simplex never calls these; they exist only to satisfy the linker.
 * If somehow called, they return info=-1 (error), which CoinUtils handles gracefully.
 */

void dgetrf_(int* m, int* n, double* a, int* lda, int* ipiv, int* info) {
    (void)m; (void)n; (void)a; (void)lda; (void)ipiv;
    *info = -1;
}

void dgetrs_(char* trans, int* n, int* nrhs, double* a, int* lda,
             int* ipiv, double* b, int* ldb, int* info) {
    (void)trans; (void)n; (void)nrhs; (void)a; (void)lda;
    (void)ipiv; (void)b; (void)ldb;
    *info = -1;
}
