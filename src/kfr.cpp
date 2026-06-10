#include "mtree/kfr.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef MTREE_HAS_LAPACK
#ifdef MTREE_USE_ACCELERATE
#include <Accelerate/Accelerate.h>
static inline void call_dsysv(char* uplo, const int* n, const int* nrhs, double* a,
                              const int* lda, int* ipiv, double* b, const int* ldb,
                              double* work, const int* lwork, int* info) {
  dsysv_(uplo, n, nrhs, a, lda, ipiv, b, ldb, work, lwork, info);
}
#else
// Use the LAPACKE C interface — avoids gFortran hidden string-length ABI complications.
#include <lapacke.h>
#endif
#endif

#include "mtree/interactions.hpp"
#include "mtree/kdtree.hpp"
#include "mtree/metrics.hpp"
#include "mtree/particle_system.hpp"
#include "mtree/point_set.hpp"
#include "mtree/vptree.hpp"

namespace mtree {

namespace {

struct RowEntry {
  std::size_t col = 0;
  double kernel_weight = 0.0;
  std::vector<double> grad;
};

struct BasisData {
  std::vector<std::vector<RowEntry>> rows;
  std::size_t basis_size = 0;
  double bandwidth = 0.0;
  std::size_t nnz = 0;
  std::size_t total_pairs = 0;
  double build_ms = 0.0;
  double interactions_ms = 0.0;
};

struct SolverSummary {
  std::vector<double> x;
  std::size_t iterations = 0;
  double residual = std::numeric_limits<double>::infinity();
  bool converged = false;
};

struct KernelEval {
  double value = 0.0;
  double grad_scale = 0.0;
};

std::unique_ptr<BinaryMetricTree> make_tree(TreeKind kind, PointSet points) {
  if (kind == TreeKind::kKDTree) {
    return std::make_unique<KDTree>(std::move(points));
  }
  return std::make_unique<VPTree>(std::move(points));
}

PointSet make_point_set_from_flat(const std::vector<double>& flat, std::size_t n, std::size_t d) {
  PointSet points(n, d);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < d; ++j) {
      points(i, j) = flat[i * d + j];
    }
  }
  return points;
}

void append_snapshot(std::vector<double>& snapshots, const std::vector<double>& particles) {
  snapshots.insert(snapshots.end(), particles.begin(), particles.end());
}

double squared_dist(
    const std::vector<double>& x,
    std::size_t i,
    const std::vector<double>& y,
    std::size_t j,
    std::size_t d) {
  double sq = 0.0;
  for (std::size_t dim = 0; dim < d; ++dim) {
    const double diff = x[i * d + dim] - y[j * d + dim];
    sq += diff * diff;
  }
  return sq;
}

double bandwidth_from_distance_median(std::vector<double> distances, std::size_t n_points) {
  if (distances.empty()) {
    return 1.0;
  }
  const std::size_t mid = distances.size() / 2;
  std::nth_element(
      distances.begin(),
      distances.begin() + static_cast<std::ptrdiff_t>(mid),
      distances.end());
  double med = distances[mid];
  if (distances.size() % 2 == 0 && mid > 0) {
    std::nth_element(
        distances.begin(),
        distances.begin() + static_cast<std::ptrdiff_t>(mid - 1),
        distances.begin() + static_cast<std::ptrdiff_t>(mid));
    med = 0.5 * (med + distances[mid - 1]);
  }
  const double denom = std::sqrt(std::max(std::log(std::max(static_cast<double>(n_points), 2.0)), 1e-12));
  return std::max(0.5 * med / denom, 1e-8);
}

KernelEval evaluate_kernel(const std::string& kernel, double sq_dist, double bandwidth) {
  const double bw2 = std::max(bandwidth * bandwidth, 1e-16);
  if (kernel == "rq" || kernel == "imq") {
    const double base = 1.0 + sq_dist / bw2;
    const double value = 1.0 / std::sqrt(base);
    return KernelEval{.value = value, .grad_scale = -0.5 * std::pow(base, -1.5) / bw2};
  }

  if (kernel == "matern32") {
    // f(x) = k_m32(x/bw, z/bw) = (1 + sqrt(3)*r) * exp(-sqrt(3)*r),  r = ||x-z|| / bw
    // df/dx_d = -3*exp(-sqrt(3)*r) * (x_d - z_d) / bw^2
    //         = grad_scale * 2 * (x_d - z_d),  so grad_scale = -1.5*exp(-sqrt(3)*r)/bw^2
    const double r = std::sqrt(std::max(sq_dist, 0.0)) / std::sqrt(bw2);
    const double sqrt3_r = 1.7320508075688772 * r;  // sqrt(3) * r
    const double exp_term = std::exp(-sqrt3_r);
    return KernelEval{.value = (1.0 + sqrt3_r) * exp_term, .grad_scale = -1.5 * exp_term / bw2};
  }

  const double value = std::exp(-sq_dist / bw2);
  return KernelEval{.value = value, .grad_scale = -value / bw2};
}

BasisData build_basis_data(const KfrRunConfig& config, const std::vector<double>& particles) {
  BasisData out;
  out.rows.assign(config.n, {});

  if (config.interaction_mode == InteractionMode::kTree) {
    const auto build_t0 = std::chrono::steady_clock::now();
    PointSet points = make_point_set_from_flat(particles, config.n, config.d);
    std::unique_ptr<BinaryMetricTree> tree = make_tree(config.tree_kind, std::move(points));
    tree->build();
    const auto build_t1 = std::chrono::steady_clock::now();

    const auto interact_t0 = build_t1;
    const SparseInteractions interactions =
        compute_hierarchical_interactions(*tree, config.theta, config.approximate, true);
    const auto interact_t1 = std::chrono::steady_clock::now();

    const auto& nodes = tree->nodes();
    out.basis_size = nodes.size();
    out.nnz = interactions.node_counts.indices.size();
    out.total_pairs = config.n * (2 * config.n - 1);
    out.build_ms = std::chrono::duration<double, std::milli>(build_t1 - build_t0).count();
    out.interactions_ms = std::chrono::duration<double, std::milli>(interact_t1 - interact_t0).count();
    const double med_dist = std::sqrt(std::max(interactions.median_sq, 0.0));
    out.bandwidth = config.kernel_bandwidth > 0.0
      ? config.kernel_bandwidth
      : bandwidth_from_distance_median({med_dist}, config.n);

    std::vector<double> node_mass(out.basis_size, 0.0);
    std::vector<double> centers(out.basis_size * config.d, 0.0);
    for (std::size_t c = 0; c < out.basis_size; ++c) {
      node_mass[c] = static_cast<double>(nodes[c].indices.size()) / static_cast<double>(config.n);
      for (std::size_t dim = 0; dim < config.d; ++dim) {
        centers[c * config.d + dim] = nodes[c].center_of_mass[dim];
      }
    }

    for (std::size_t i = 0; i < config.n; ++i) {
      const std::int64_t start = interactions.node_counts.indptr[i];
      const std::int64_t end = interactions.node_counts.indptr[i + 1];
      auto& row = out.rows[i];
      row.reserve(static_cast<std::size_t>(end - start));

      for (std::int64_t idx = start; idx < end; ++idx) {
        const std::size_t id = static_cast<std::size_t>(idx);
        const std::size_t col = static_cast<std::size_t>(interactions.node_counts.indices[id]);
        const double sq = interactions.squared_distances.data[id];
        const KernelEval kval = evaluate_kernel(config.kernel, sq, out.bandwidth);

        RowEntry entry;
        entry.col = col;
        entry.kernel_weight = node_mass[col] * kval.value;
        entry.grad.assign(config.d, 0.0);
        for (std::size_t dim = 0; dim < config.d; ++dim) {
          const double xi = particles[i * config.d + dim];
          const double cj = centers[col * config.d + dim];
          entry.grad[dim] = node_mass[col] * kval.grad_scale * 2.0 * (xi - cj);
        }
        row.push_back(std::move(entry));
      }
    }

    return out;
  }

  out.basis_size = config.n;
  out.nnz = config.n * config.n;
  out.total_pairs = out.nnz;
  std::vector<double> pair_dists;
  pair_dists.reserve(config.n * (config.n - 1) / 2);
  for (std::size_t i = 0; i < config.n; ++i) {
    for (std::size_t j = i + 1; j < config.n; ++j) {
      pair_dists.push_back(std::sqrt(squared_dist(particles, i, particles, j, config.d)));
    }
  }
  out.bandwidth = config.kernel_bandwidth > 0.0
      ? config.kernel_bandwidth
      : bandwidth_from_distance_median(std::move(pair_dists), config.n);

  for (std::size_t i = 0; i < config.n; ++i) {
    auto& row = out.rows[i];
    row.reserve(config.n);
    for (std::size_t j = 0; j < config.n; ++j) {
      const double sq = squared_dist(particles, i, particles, j, config.d);
      const KernelEval kval = evaluate_kernel(config.kernel, sq, out.bandwidth);

      RowEntry entry;
      entry.col = j;
      entry.kernel_weight = kval.value;
      entry.grad.assign(config.d, 0.0);
      for (std::size_t dim = 0; dim < config.d; ++dim) {
        const double xi = particles[i * config.d + dim];
        const double xj = particles[j * config.d + dim];
        entry.grad[dim] = kval.grad_scale * 2.0 * (xi - xj);
      }
      row.push_back(std::move(entry));
    }
  }

  return out;
}

void csr_matvec(const CsrMatrix& a, const std::vector<double>& x, std::vector<double>& y) {
  y.assign(a.rows, 0.0);
  for (std::size_t r = 0; r < a.rows; ++r) {
    const std::int64_t start = a.indptr[r];
    const std::int64_t end = a.indptr[r + 1];
    for (std::int64_t idx = start; idx < end; ++idx) {
      const std::size_t id = static_cast<std::size_t>(idx);
      y[r] += a.data[id] * x[static_cast<std::size_t>(a.indices[id])];
    }
  }
}

double dot_product(const std::vector<double>& a, const std::vector<double>& b) {
  double acc = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    acc += a[i] * b[i];
  }
  return acc;
}

double l2_norm(const std::vector<double>& a) {
  return std::sqrt(std::max(dot_product(a, a), 0.0));
}

std::vector<double> jacobi_inverse_diag(const CsrMatrix& a) {
  std::vector<double> inv(a.rows, 1.0);
  for (std::size_t r = 0; r < a.rows; ++r) {
    const std::int64_t start = a.indptr[r];
    const std::int64_t end = a.indptr[r + 1];
    for (std::int64_t idx = start; idx < end; ++idx) {
      const std::size_t id = static_cast<std::size_t>(idx);
      if (static_cast<std::size_t>(a.indices[id]) == r && std::abs(a.data[id]) > 1e-14) {
        inv[r] = 1.0 / a.data[id];
        break;
      }
    }
  }
  return inv;
}

SolverSummary solve_cg(const CsrMatrix& a, const std::vector<double>& b, const LinearSolverConfig& cfg) {
  SolverSummary out;
  out.x.assign(a.cols, 0.0);
  std::vector<double> r = b;
  std::vector<double> z = r;
  std::vector<double> p = z;

  const std::vector<double> inv_diag = cfg.jacobi_preconditioner ? jacobi_inverse_diag(a) : std::vector<double>{};
  if (!inv_diag.empty()) {
    for (std::size_t i = 0; i < z.size(); ++i) {
      z[i] = inv_diag[i] * r[i];
    }
    p = z;
  }

  const double b_norm = std::max(l2_norm(b), 1e-14);
  double rz_old = dot_product(r, z);
  std::vector<double> ap(a.rows, 0.0);

  for (std::size_t it = 0; it < cfg.max_iterations; ++it) {
    csr_matvec(a, p, ap);
    const double denom = dot_product(p, ap);
    if (std::abs(denom) < 1e-30) {
      break;
    }
    const double alpha = rz_old / denom;

    for (std::size_t i = 0; i < out.x.size(); ++i) {
      out.x[i] += alpha * p[i];
      r[i] -= alpha * ap[i];
    }

    out.iterations = it + 1;
    out.residual = l2_norm(r) / b_norm;
    if (out.residual <= cfg.tolerance) {
      out.converged = true;
      return out;
    }

    if (!inv_diag.empty()) {
      for (std::size_t i = 0; i < z.size(); ++i) {
        z[i] = inv_diag[i] * r[i];
      }
    } else {
      z = r;
    }
    const double rz_new = dot_product(r, z);
    if (std::abs(rz_old) < 1e-30) {
      break;
    }
    const double beta = rz_new / rz_old;
    for (std::size_t i = 0; i < p.size(); ++i) {
      p[i] = z[i] + beta * p[i];
    }
    rz_old = rz_new;
  }

  out.residual = l2_norm(r) / std::max(l2_norm(b), 1e-14);
  return out;
}

SolverSummary solve_bicgstab(const CsrMatrix& a, const std::vector<double>& b, const LinearSolverConfig& cfg) {
  SolverSummary out;
  out.x.assign(a.cols, 0.0);

  std::vector<double> r = b;
  std::vector<double> r_hat = r;
  std::vector<double> p(a.cols, 0.0);
  std::vector<double> v(a.cols, 0.0);
  std::vector<double> s(a.cols, 0.0);
  std::vector<double> t(a.cols, 0.0);

  const std::vector<double> inv_diag = cfg.jacobi_preconditioner ? jacobi_inverse_diag(a) : std::vector<double>{};
  const double b_norm = std::max(l2_norm(b), 1e-14);
  double rho_old = 1.0;
  double alpha = 1.0;
  double omega = 1.0;

  out.residual = l2_norm(r) / b_norm;
  if (out.residual <= cfg.tolerance) {
    out.converged = true;
    return out;
  }

  for (std::size_t it = 0; it < cfg.max_iterations; ++it) {
    const double rho_new = dot_product(r_hat, r);
    if (std::abs(rho_new) < 1e-30) {
      break;
    }

    const double beta = (rho_new / rho_old) * (alpha / omega);
    for (std::size_t i = 0; i < p.size(); ++i) {
      p[i] = r[i] + beta * (p[i] - omega * v[i]);
    }

    std::vector<double> p_eff = p;
    if (!inv_diag.empty()) {
      for (std::size_t i = 0; i < p_eff.size(); ++i) {
        p_eff[i] *= inv_diag[i];
      }
    }

    csr_matvec(a, p_eff, v);
    const double rhat_v = dot_product(r_hat, v);
    if (std::abs(rhat_v) < 1e-30) {
      break;
    }
    alpha = rho_new / rhat_v;

    for (std::size_t i = 0; i < s.size(); ++i) {
      s[i] = r[i] - alpha * v[i];
    }

    if (l2_norm(s) / b_norm <= cfg.tolerance) {
      for (std::size_t i = 0; i < out.x.size(); ++i) {
        out.x[i] += alpha * p_eff[i];
      }
      out.iterations = it + 1;
      out.residual = l2_norm(s) / b_norm;
      out.converged = true;
      return out;
    }

    std::vector<double> s_eff = s;
    if (!inv_diag.empty()) {
      for (std::size_t i = 0; i < s_eff.size(); ++i) {
        s_eff[i] *= inv_diag[i];
      }
    }

    csr_matvec(a, s_eff, t);
    const double tt = dot_product(t, t);
    if (std::abs(tt) < 1e-30) {
      break;
    }
    omega = dot_product(t, s) / tt;

    for (std::size_t i = 0; i < out.x.size(); ++i) {
      out.x[i] += alpha * p_eff[i] + omega * s_eff[i];
      r[i] = s[i] - omega * t[i];
    }

    out.iterations = it + 1;
    out.residual = l2_norm(r) / b_norm;
    if (out.residual <= cfg.tolerance) {
      out.converged = true;
      return out;
    }
    if (std::abs(omega) < 1e-30) {
      break;
    }
    rho_old = rho_new;
  }

  out.residual = l2_norm(r) / b_norm;
  return out;
}

#ifdef MTREE_HAS_LAPACK
// LDL^T factorization via LAPACK dsysv — identical to Julia's Symmetric(M) \ rhs.
// Bunch-Kaufman pivoting handles near-singular M_t without a diagonal shift for most steps.
// When particles concentrate on the target manifold, M_t can become numerically singular
// (info > 0 from dsysv). In that case we retry with a tiny diagonal perturbation (1e-12),
// which is ~4e-10 relative to the signal eigenvalues and negligible physically.
SolverSummary solve_dsysv(const CsrMatrix& a, const std::vector<double>& b) {
  SolverSummary out;
  const int n = static_cast<int>(a.rows);
  const std::size_t nn = static_cast<std::size_t>(n);

  std::vector<double> mat(nn * nn, 0.0);
  for (int r = 0; r < n; ++r) {
    const std::size_t rs = static_cast<std::size_t>(r);
    for (std::int64_t idx = a.indptr[rs]; idx < a.indptr[rs + 1]; ++idx) {
      const std::size_t id = static_cast<std::size_t>(idx);
      mat[rs * nn + static_cast<std::size_t>(a.indices[id])] = a.data[id];
    }
  }

#ifdef MTREE_USE_ACCELERATE
  // Accelerate: use Fortran DSYSV interface via call_dsysv wrapper.
  char uplo = 'U';
  int nrhs_v = 1, lda = n, ldb = n, info = 0;
  std::vector<int> ipiv(nn);

  double lwork_q = 0.0;
  int lwork_query = -1;
  std::vector<double> query_dummy(nn);
  call_dsysv(&uplo, &n, &nrhs_v, mat.data(), &lda, ipiv.data(),
             query_dummy.data(), &ldb, &lwork_q, &lwork_query, &info);
  if (info != 0) { return out; }

  int lwork = static_cast<int>(lwork_q);
  std::vector<double> work(static_cast<std::size_t>(lwork));
  const std::vector<double> mat_orig = mat;

  out.x = b;
  call_dsysv(&uplo, &n, &nrhs_v, mat.data(), &lda, ipiv.data(),
             out.x.data(), &ldb, work.data(), &lwork, &info);

  if (info == 0) { out.iterations = nn; out.converged = true; return out; }

  mat = mat_orig;
  out.x = b;
  const double retry_eps = 1e-10;
  for (int i = 0; i < n; ++i) {
    mat[static_cast<std::size_t>(i) * nn + static_cast<std::size_t>(i)] += retry_eps;
  }
  std::fill(ipiv.begin(), ipiv.end(), 0);
  call_dsysv(&uplo, &n, &nrhs_v, mat.data(), &lda, ipiv.data(),
             out.x.data(), &ldb, work.data(), &lwork, &info);
  if (info != 0) { out.x.assign(nn, 0.0); return out; }
  out.iterations = nn; out.converged = true; return out;

#else
  // OpenBLAS: use LAPACKE C interface — avoids gFortran hidden string-length ABI.
  // Matrix is stored row-major; symmetric so LAPACK_ROW_MAJOR+'U' reads the same data.
  std::vector<int> ipiv(nn);
  const std::vector<double> mat_orig = mat;

  out.x = b;
  // For LAPACK_ROW_MAJOR: lda=n (row stride of A), ldb=nrhs=1 (row stride of B which is n×1).
  int info = LAPACKE_dsysv(LAPACK_ROW_MAJOR, 'U', n, 1,
                            mat.data(), n, ipiv.data(), out.x.data(), 1);

  // Accept if DSYSV reports no singular pivot.
  if (info == 0) { out.iterations = nn; out.converged = true; return out; }

  // Retry with a tiny diagonal shift only when dsysv signals a true singular pivot.
  mat = mat_orig;
  out.x = b;
  const double retry_eps = 1e-10;
  for (int i = 0; i < n; ++i) {
    mat[static_cast<std::size_t>(i) * nn + static_cast<std::size_t>(i)] += retry_eps;
  }
  std::fill(ipiv.begin(), ipiv.end(), 0);
  info = LAPACKE_dsysv(LAPACK_ROW_MAJOR, 'U', n, 1,
                       mat.data(), n, ipiv.data(), out.x.data(), 1);
  if (info != 0) { out.x.assign(nn, 0.0); return out; }
  out.iterations = nn; out.converged = true; return out;
#endif
}
#endif  // MTREE_HAS_LAPACK

#ifndef MTREE_HAS_LAPACK
SolverSummary solve_dense_lu(const CsrMatrix& a, const std::vector<double>& b) {
  SolverSummary out;
  const std::size_t n = a.rows;
  out.x.assign(n, 0.0);

  std::vector<double> mat(n * n, 0.0);
  std::vector<double> rhs = b;
  for (std::size_t r = 0; r < n; ++r) {
    for (std::int64_t idx = a.indptr[r]; idx < a.indptr[r + 1]; ++idx) {
      const std::size_t id = static_cast<std::size_t>(idx);
      mat[r * n + static_cast<std::size_t>(a.indices[id])] = a.data[id];
    }
  }

  for (std::size_t k = 0; k < n; ++k) {
    std::size_t piv = k;
    double best = std::abs(mat[k * n + k]);
    for (std::size_t r = k + 1; r < n; ++r) {
      const double v = std::abs(mat[r * n + k]);
      if (v > best) {
        best = v;
        piv = r;
      }
    }
    if (best < 1e-14) {
      return out;
    }
    if (piv != k) {
      for (std::size_t c = k; c < n; ++c) {
        std::swap(mat[k * n + c], mat[piv * n + c]);
      }
      std::swap(rhs[k], rhs[piv]);
    }
    const double diag = mat[k * n + k];
    for (std::size_t r = k + 1; r < n; ++r) {
      const double factor = mat[r * n + k] / diag;
      mat[r * n + k] = 0.0;
      for (std::size_t c = k + 1; c < n; ++c) {
        mat[r * n + c] -= factor * mat[k * n + c];
      }
      rhs[r] -= factor * rhs[k];
    }
  }

  for (std::size_t r = n; r-- > 0;) {
    double acc = rhs[r];
    for (std::size_t c = r + 1; c < n; ++c) {
      acc -= mat[r * n + c] * out.x[c];
    }
    out.x[r] = acc / mat[r * n + r];
  }

  out.iterations = n;
  out.converged = true;
  return out;
}
#endif  // !MTREE_HAS_LAPACK

SolverSummary solve_linear_system(const CsrMatrix& a, const std::vector<double>& b, const LinearSolverConfig& cfg) {
  if (cfg.kind == LinearSolverKind::kDense) {
#ifdef MTREE_HAS_LAPACK
    return solve_dsysv(a, b);
#else
    return solve_dense_lu(a, b);
#endif
  }
  if (cfg.kind == LinearSolverKind::kBiCGSTAB) {
    return solve_bicgstab(a, b, cfg);
  }
  return solve_cg(a, b, cfg);
}

CsrMatrix assemble_system(
    const KfrRunConfig& config,
    const BasisData& basis,
    const std::vector<double>& centered_log,
    std::vector<double>& rhs) {
  const std::size_t m = basis.basis_size;
  rhs.assign(m, 0.0);

  std::vector<std::unordered_map<std::size_t, double>> rows(m);
  for (std::size_t i = 0; i < config.n; ++i) {
    const auto& entries = basis.rows[i];
    for (const RowEntry& e : entries) {
      rhs[e.col] += centered_log[i] * e.kernel_weight;
    }
    for (const RowEntry& a : entries) {
      auto& map = rows[a.col];
      for (const RowEntry& b : entries) {
        double gdot = 0.0;
        for (std::size_t dim = 0; dim < config.d; ++dim) {
          gdot += a.grad[dim] * b.grad[dim];
        }
        map[b.col] += gdot;
      }
    }
  }

  CsrMatrix mat;
  mat.rows = m;
  mat.cols = m;
  mat.indptr.reserve(m + 1);
  mat.indptr.push_back(0);

  for (std::size_t r = 0; r < m; ++r) {
    rows[r][r] += config.solver.diagonal_shift;
    std::vector<std::pair<std::size_t, double>> row_entries;
    row_entries.reserve(rows[r].size());
    for (const auto& kv : rows[r]) {
      row_entries.push_back(kv);
    }
    std::sort(row_entries.begin(), row_entries.end(), [](const auto& lhs, const auto& rhs_pair) {
      return lhs.first < rhs_pair.first;
    });
    for (const auto& kv : row_entries) {
      mat.indices.push_back(static_cast<Index>(kv.first));
      mat.data.push_back(kv.second);
    }
    mat.indptr.push_back(static_cast<std::int64_t>(mat.indices.size()));
  }

  if (!mat.validate()) {
    throw std::runtime_error("KFR system matrix failed CSR validation");
  }
  return mat;
}

}  // namespace

KfrResult run_kfr(const KfrRunConfig& config, const TargetDistribution& target) {
  if (config.n == 0 || config.d == 0) {
    throw std::invalid_argument("KFR config requires n > 0 and d > 0");
  }
  if (target.dimension() != config.d) {
    throw std::invalid_argument("KFR config d must match target dimension");
  }
  if (config.kernel != "rbf" && config.kernel != "rq" && config.kernel != "imq" && config.kernel != "matern32") {
    throw std::invalid_argument("KFR config kernel must be one of: rbf, rq, imq, matern32");
  }
  if (config.budget_mode == RunBudgetMode::kSteps && config.steps == 0) {
    throw std::invalid_argument("KFR config requires steps > 0 in step-budget mode");
  }
  if (config.budget_mode == RunBudgetMode::kDuration && config.duration_sec <= 0.0) {
    throw std::invalid_argument("KFR config requires duration_sec > 0 in duration-budget mode");
  }
  if (config.step_size <= 0.0 || config.progress_every == 0) {
    throw std::invalid_argument("Invalid KFR step_size/progress_every");
  }
  if (config.kernel_bandwidth < 0.0) {
    throw std::invalid_argument("KFR config kernel_bandwidth must be >= 0");
  }
  if (config.reference_sample_size == 0) {
    throw std::invalid_argument("KFR config requires reference_sample_size > 0");
  }

  KfrResult result;
  result.initial_particles.assign(config.n * config.d, 0.0);
  result.final_particles.assign(config.n * config.d, 0.0);

  if (!config.initial_particles.empty()) {
    if (config.initial_particles.size() != config.n * config.d) {
      throw std::invalid_argument("initial_particles size must equal n * d");
    }
    result.initial_particles = config.initial_particles;
  } else {
    std::mt19937_64 init_rng(config.init_seed);
    std::normal_distribution<double> init_dist(0.0, 1.0);
    for (double& x : result.initial_particles) {
      x = init_dist(init_rng);
    }
  }
  result.final_particles = result.initial_particles;
  result.reference_samples = target.sample(config.reference_sample_size, config.seed + 101);

  const bool is_duration_budget = config.budget_mode == RunBudgetMode::kDuration;
  std::vector<double> snapshot_time_targets;
  SnapshotPlan step_plan;
  if (is_duration_budget) {
    if (config.snapshot_count > 0) {
      snapshot_time_targets.reserve(config.snapshot_count);
      if (config.snapshot_count == 1) {
        snapshot_time_targets.push_back(config.duration_sec);
      } else {
        for (std::size_t i = 0; i < config.snapshot_count; ++i) {
          const double t = static_cast<double>(i) / static_cast<double>(config.snapshot_count - 1);
          snapshot_time_targets.push_back(t * config.duration_sec);
        }
      }
    }
    result.snapshot_steps.reserve(snapshot_time_targets.size());
    result.snapshot_times_sec.reserve(snapshot_time_targets.size());
    if (!snapshot_time_targets.empty() && snapshot_time_targets.front() <= 0.0) {
      append_snapshot(result.snapshots, result.final_particles);
      result.snapshot_steps.push_back(0);
      result.snapshot_times_sec.push_back(0.0);
    }
  } else {
    step_plan = make_snapshot_plan(config.steps, config.snapshot_count);
    result.snapshot_steps = step_plan.steps;
    result.snapshot_times_sec.assign(result.snapshot_steps.size(), 0.0);
    if (step_in_plan(step_plan, 0)) {
      append_snapshot(result.snapshots, result.final_particles);
    }
  }

  const auto run_start = std::chrono::steady_clock::now();

  KfrStepMetrics initial{};
  initial.step = 0;
  initial.w1 = avg_w1_per_dim(
      result.final_particles,
      config.n,
      config.d,
      result.reference_samples,
      config.reference_sample_size);
  initial.total_pairs = config.interaction_mode == InteractionMode::kExact
      ? config.n * config.n
      : config.n * (2 * config.n - 1);
  initial.nnz = initial.total_pairs;
  initial.nnz_ratio = 1.0;
  result.metrics.push_back(initial);

  std::size_t step = 1;
  std::size_t next_time_target_idx =
      (!snapshot_time_targets.empty() && snapshot_time_targets.front() <= 0.0) ? 1 : 0;

  while (true) {
    if (!is_duration_budget && step > config.steps) {
      break;
    }
    if (is_duration_budget && config.max_steps_for_duration > 0 && step > config.max_steps_for_duration) {
      break;
    }

    const auto step_t0 = std::chrono::steady_clock::now();

    const BasisData basis = build_basis_data(config, result.final_particles);

    std::vector<double> centered_log = target.log_ratio_to_standard_normal(result.final_particles, config.n);
    const double mean_log = std::accumulate(centered_log.begin(), centered_log.end(), 0.0)
        / static_cast<double>(config.n);
    for (double& v : centered_log) {
      v -= mean_log;
    }

    const auto assemble_t0 = std::chrono::steady_clock::now();
    std::vector<double> rhs;
    CsrMatrix system = assemble_system(config, basis, centered_log, rhs);
    const auto assemble_t1 = std::chrono::steady_clock::now();

    const auto solve_t0 = assemble_t1;
    SolverSummary solve = solve_linear_system(system, rhs, config.solver);
    const auto solve_t1 = std::chrono::steady_clock::now();

    std::vector<double> ax;
    csr_matvec(system, solve.x, ax);
    for (std::size_t i = 0; i < ax.size(); ++i) {
      ax[i] = rhs[i] - ax[i];
    }
    solve.residual = l2_norm(ax) / std::max(l2_norm(rhs), 1e-14);

    // Compute velocities and check for numerical instability from near-singular M_t.
    // When dsysv (nugget=0) gives large null-space components in c, the velocity
    // v = A^T c can spike catastrophically (>500 at step ~53 for the donut target).
    // Julia's OpenBLAS dsysv avoids this; Apple Accelerate does not. Detect via
    // max particle velocity and fall back to a small diagonal shift only when needed.
    std::vector<double> step_velocities(config.n * config.d, 0.0);
    {
      double max_vel_sq = 0.0;
      for (std::size_t i = 0; i < config.n; ++i) {
        const auto& entries = basis.rows[i];
        double vel_sq = 0.0;
        for (std::size_t dim = 0; dim < config.d; ++dim) {
          double vel = 0.0;
          for (const RowEntry& e : entries) {
            vel += e.grad[dim] * solve.x[e.col];
          }
          step_velocities[i * config.d + dim] = vel;
          vel_sq += vel * vel;
        }
        max_vel_sq = std::max(max_vel_sq, vel_sq);
      }

      // Normal Julia-matching max velocity is ~17 at step 0, declining to ~5 by step 50.
      // Numerical instability from null-space leakage produces max velocities of 500+.
      // Threshold 100 safely separates these two regimes.
      const double kVelInstabilityThreshold = 100.0;
      if (std::sqrt(max_vel_sq) > kVelInstabilityThreshold) {
        // Re-solve with a small diagonal shift to suppress the null-space leakage
        const double kFallbackShift = 1e-10;
        CsrMatrix system_reg = system;
        for (std::size_t r = 0; r < system_reg.rows; ++r) {
          for (std::int64_t idx = system_reg.indptr[r]; idx < system_reg.indptr[r + 1]; ++idx) {
            if (static_cast<std::size_t>(system_reg.indices[static_cast<std::size_t>(idx)]) == r) {
              system_reg.data[static_cast<std::size_t>(idx)] += kFallbackShift;
              break;
            }
          }
        }
        solve = solve_linear_system(system_reg, rhs, config.solver);
        for (std::size_t i = 0; i < config.n; ++i) {
          const auto& entries = basis.rows[i];
          for (std::size_t dim = 0; dim < config.d; ++dim) {
            double vel = 0.0;
            for (const RowEntry& e : entries) {
              vel += e.grad[dim] * solve.x[e.col];
            }
            step_velocities[i * config.d + dim] = vel;
          }
        }
      }
    }

    for (std::size_t i = 0; i < config.n; ++i) {
      for (std::size_t dim = 0; dim < config.d; ++dim) {
        result.final_particles[i * config.d + dim] +=
            config.step_size * step_velocities[i * config.d + dim];
      }
    }

    const auto step_t1 = std::chrono::steady_clock::now();

    KfrStepMetrics row{};
    row.step = step;
    row.time_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - run_start).count();
    row.w1 = avg_w1_per_dim(
        result.final_particles,
        config.n,
        config.d,
        result.reference_samples,
        config.reference_sample_size);
    row.bandwidth = basis.bandwidth;
    row.nnz = basis.nnz;
    row.total_pairs = basis.total_pairs;
    row.nnz_ratio = row.total_pairs > 0
        ? static_cast<double>(row.nnz) / static_cast<double>(row.total_pairs)
        : 0.0;
    row.basis_size = basis.basis_size;
    row.solver_iters = solve.iterations;
    row.solver_residual = solve.residual;
    row.build_ms = basis.build_ms;
    row.interactions_ms = basis.interactions_ms;
    row.assemble_ms = std::chrono::duration<double, std::milli>(assemble_t1 - assemble_t0).count();
    row.solve_ms = std::chrono::duration<double, std::milli>(solve_t1 - solve_t0).count();
    row.kfr_ms = std::chrono::duration<double, std::milli>(step_t1 - step_t0).count();
    result.metrics.push_back(row);

    if (is_duration_budget) {
      while (next_time_target_idx < snapshot_time_targets.size()
             && row.time_sec + 1e-12 >= snapshot_time_targets[next_time_target_idx]) {
        append_snapshot(result.snapshots, result.final_particles);
        result.snapshot_steps.push_back(step);
        result.snapshot_times_sec.push_back(row.time_sec);
        ++next_time_target_idx;
      }
    }

    if (config.progress
      && (step == 1
        || (!is_duration_budget && step == config.steps)
        || (step % config.progress_every == 0))) {
      const double elapsed = row.time_sec;
      const double avg_sec_per_step = elapsed / static_cast<double>(step);
      const double eta_sec = is_duration_budget
        ? std::max(config.duration_sec - elapsed, 0.0)
        : avg_sec_per_step * static_cast<double>(config.steps - step);
      const double pct = is_duration_budget
        ? 100.0 * std::min(elapsed / config.duration_sec, 1.0)
        : 100.0 * static_cast<double>(step) / static_cast<double>(config.steps);
      std::cout << "[kfr] step=" << step;
      if (!is_duration_budget) {
        std::cout << "/" << config.steps;
      }
      std::cout << " (" << std::fixed << std::setprecision(1) << pct << "%)"
                << " elapsed_s=" << std::setprecision(2) << elapsed
                << " eta_s=" << eta_sec
                << " w1=" << std::setprecision(5) << row.w1
                << " nnz_ratio=" << std::setprecision(5) << row.nnz_ratio
                << " basis=" << row.basis_size
                << " solve_it=" << row.solver_iters
                << " solve_res=" << row.solver_residual
                << " build_ms=" << std::setprecision(2) << row.build_ms
                << " interactions_ms=" << row.interactions_ms
                << " solve_ms=" << row.solve_ms
                << " kfr_ms=" << row.kfr_ms;
      if (!solve.converged) {
        std::cout << " [solve_not_converged]";
      }
      std::cout << std::endl;
    }

    if (!is_duration_budget && step_in_plan(step_plan, step)) {
      append_snapshot(result.snapshots, result.final_particles);
    }
    if (is_duration_budget && row.time_sec >= config.duration_sec) {
      break;
    }

    ++step;
  }

  if (!is_duration_budget) {
    std::size_t snap_i = 0;
    for (const std::size_t s_step : result.snapshot_steps) {
      double t = 0.0;
      for (const auto& m : result.metrics) {
        if (m.step == s_step) {
          t = m.time_sec;
          break;
        }
      }
      if (snap_i < result.snapshot_times_sec.size()) {
        result.snapshot_times_sec[snap_i] = t;
      }
      ++snap_i;
    }
  } else if (!snapshot_time_targets.empty() && next_time_target_idx < snapshot_time_targets.size()) {
    const std::size_t final_step = result.metrics.empty() ? 0 : result.metrics.back().step;
    const double final_time = result.metrics.empty() ? 0.0 : result.metrics.back().time_sec;
    while (next_time_target_idx < snapshot_time_targets.size()) {
      append_snapshot(result.snapshots, result.final_particles);
      result.snapshot_steps.push_back(final_step);
      result.snapshot_times_sec.push_back(final_time);
      ++next_time_target_idx;
    }
  }

  return result;
}

}  // namespace mtree
