/* Apple Accelerate sparse LU for eurelaps_lung (linear_solver "accelerate"), called through ctypes
   by accelerate.py. Accelerate's Sparse API is C with structures passed by value and inline
   functions in its headers: this file turns it into plain functions of pointers.

   The matrix is square, n x n, compressed sparse column (columnStarts long, rowIndices int, values
   double). acc_symbolic: ordering and symbolic analysis of a pattern (made once per pattern: the
   tangent's pattern does not change within a run); acc_numeric: the LU factors of values on that
   pattern; acc_solve: B (n x nrhs, column-major) overwritten by A^-1 B.

   Build (macOS >= 15.5: SparseFactorizationLU), universal:
     clang -O2 -shared -fPIC -arch arm64 -arch x86_64 -mmacosx-version-min=15.5 \
           -o libaccsparse.dylib accelerate.c -framework Accelerate
   or python -m eurelaps_lung.fem.solvers.accelerate --build */
#include <Accelerate/Accelerate.h>
#include <stdlib.h>
#include <string.h>

typedef struct { SparseOpaqueSymbolicFactorization f; SparseMatrixStructure st; } AccSymbolic;
typedef struct { SparseOpaqueFactorization_Double f; } AccNumeric;

static char last_error[512];
static void report(const char *m) { strncpy(last_error, m, sizeof(last_error) - 1); }
const char *acc_last_error(void) { return last_error; }

void *acc_symbolic(int n, long *colptr, int *rowind, int kind, int order, int *status) {
  AccSymbolic *h = calloc(1, sizeof(AccSymbolic));
  SparseAttributes_t att = {0};
  att.kind = SparseOrdinary;
  h->st = (SparseMatrixStructure){ .rowCount = n, .columnCount = n, .columnStarts = colptr,
                                   .rowIndices = rowind, .attributes = att, .blockSize = 1 };
  SparseSymbolicFactorOptions so = { .control = SparseDefaultControl, .orderMethod = (SparseOrder_t)order,
                                     .order = NULL, .ignoreRowsAndColumns = NULL,
                                     .malloc = malloc, .free = free, .reportError = report };
  h->f = SparseFactor((SparseFactorization_t)kind, h->st, so);
  *status = h->f.status;
  return h;
}

void *acc_numeric(void *sym, double *values, double pivot_tol, int *status) {
  AccSymbolic *s = sym;
  AccNumeric *h = calloc(1, sizeof(AccNumeric));
  SparseMatrix_Double A = { .structure = s->st, .data = values };
  SparseNumericFactorOptions no = { .control = SparseDefaultControl, .scalingMethod = SparseScalingDefault,
                                    .scaling = NULL, .pivotTolerance = pivot_tol, .zeroTolerance = 0.0 };
  h->f = SparseFactor(s->f, A, no);
  *status = h->f.status;
  return h;
}

int acc_solve(void *num, double *B, int n, int nrhs) {
  AccNumeric *h = num;
  if (h->f.status != SparseStatusOK) return -1;
  DenseMatrix_Double XB = { .rowCount = n, .columnCount = nrhs, .columnStride = n,
                            .attributes = {0}, .data = B };
  SparseSolve(h->f, XB);
  return 0;
}

void acc_free_numeric(void *num) {
  AccNumeric *h = num;
  if (!h) return;
  SparseCleanup(h->f);
  free(h);
}

void acc_free_symbolic(void *sym) {
  AccSymbolic *h = sym;
  if (!h) return;
  SparseCleanup(h->f);
  free(h);
}
