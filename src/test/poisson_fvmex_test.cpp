#include "cfd/debug/printer.hpp"
#include "cfd/fvm/fvm_extended_collocations.hpp"
#include "cfd/fvm/fvm_gradient.hpp"
#include "cfd/grid/grid1d.hpp"
#include "cfd/grid/regular_grid2d.hpp"
#include "cfd/grid/unstructured_grid2d.hpp"
#include "cfd/grid/vtk.hpp"
#include "cfd/mat/csrmat.hpp"
#include "cfd/mat/lodmat.hpp"
#include "cfd/mat/sparse_matrix_solver.hpp"
#include "cfd27_test.hpp"
#include "utils/filesystem.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

using namespace cfd;

namespace {

class IProblem {
public:
    virtual ~IProblem() = default;
    virtual double exact_solution(Point p) const = 0;
    virtual double f(Point p) const = 0;

    // returns norm2(u - u_exact)
    double solve() {
        // 1. build SLAE
        CsrMatrix mat = approximate_lhs();
        std::vector<double> rhs = approximate_rhs();

        // 2. solve SLAE
        AmgcMatrixSolver solver; // iterative SLAE solver
        solver.set_matrix(mat);
        solver.solve(rhs, u_);

        // 3. compute norm2
        return compute_norm2();
    }

    // saves numerical and exact solution into the vtk format
    void save_vtk(const std::string& filename) const {
        // save grid
        grid_->save_vtk(filename);

        // save numerical solution
        VtkUtils::add_cell_data(u_, "numerical", filename, grid_->n_cells());

        // save exact solution
        std::vector<double> exact(grid_->n_cells());
        for (size_t i = 0; i < grid_->n_cells(); ++i) {
            exact[i] = exact_solution(grid_->cell_center(i));
        }
        VtkUtils::add_cell_data(exact, "exact", filename);
    }

    std::shared_ptr<const IGrid> grid() const {
        return grid_;
    }

protected:
    IProblem(std::shared_ptr<IGrid> grid) : grid_(grid), ecol_(*grid_), u_(ecol_.size(), 0.0){};

    std::shared_ptr<IGrid> grid_;
    const FvmExtendedCollocations ecol_;
    std::vector<double> u_;

    virtual CsrMatrix approximate_lhs() const {
        LodMatrix mat(ecol_.size());

        // internal
        for (size_t iface = 0; iface < grid_->n_faces(); ++iface) {
            // neighbour collocation points for the given face
            auto [icolloc, jcolloc] = ecol_.tab_face_colloc(iface);
            Point xi = ecol_.points[icolloc];
            Point xj = ecol_.points[jcolloc];
            double h = vector_abs(xj - xi);
            double v = grid_->face_area(iface) / h;
            mat.add_value(icolloc, icolloc, v);
            mat.add_value(jcolloc, jcolloc, v);
            mat.add_value(icolloc, jcolloc, -v);
            mat.add_value(jcolloc, icolloc, -v);
        }
        // boundary: dirichlet
        for (size_t icolloc: ecol_.face_collocations) {
            mat.set_unit_row(icolloc);
        }
        return mat.to_csr();
    }

    virtual std::vector<double> approximate_rhs() const {
        std::vector<double> rhs(ecol_.size(), 0.0);
        // internal
        for (size_t icolloc: ecol_.cell_collocations) {
            double value = f(ecol_.points[icolloc]);
            size_t icell = ecol_.cell_index(icolloc);
            double volume = grid_->cell_volume(icell);
            rhs[icell] = value * volume;
        }
        // boundary: dirichlet
        for (size_t iface: grid_->boundary_faces()) {
            // linear index of boundary collocation point
            size_t icolloc = ecol_.boundary_colloc(iface);
            rhs[icolloc] = exact_solution(grid_->face_center(iface));
        }
        return rhs;
    }

    double compute_norm2() const {
        double norm2 = 0;
        double full_area = 0;
        for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
            double diff = u_[icell] - exact_solution(grid_->cell_center(icell));
            norm2 += grid_->cell_volume(icell) * diff * diff;
            full_area += grid_->cell_volume(icell);
        }
        return std::sqrt(norm2 / full_area);
    }
};

/////////////////////////////////////////////////
// 2D Worker
/////////////////////////////////////////////////
class Problem2D : public IProblem {
public:
    Problem2D(std::shared_ptr<IGrid2D> grid) : IProblem(grid) {}

    // u(x) = sin(10*x^2)
    double exact_solution(Point p) const override {
        double x = p.x;
        double y = p.y;
        return sin(2 * M_PI * x + 3) + cos(10 * y * y);
    }

    // -d^2 u(x)/d x^2
    double f(Point p) const override {
        double x = p.x;
        double y = p.y;
        return 20.0 * sin(10 * y * y) + 400 * y * y * cos(10 * y * y) + 4 * M_PI * M_PI * sin(2 * M_PI * x + 3);
    }
};

enum class GradientMethod { Gauss, LeastSquares };
enum class SkewMethod { Rotation, Projection, InverseProjection };

const std::array<GradientMethod, 2> gradient_methods = {
    GradientMethod::Gauss, GradientMethod::LeastSquares};
const std::array<SkewMethod, 3> skew_methods = {
    SkewMethod::Rotation, SkewMethod::Projection, SkewMethod::InverseProjection};
const std::array<size_t, 8> resolutions = {10, 20, 40, 80, 160, 320, 640, 1000};
const std::array<size_t, 5> correction_counts = {1, 3, 5, 7, 10};

const char* gradient_name(GradientMethod method) {
    return method == GradientMethod::Gauss ? "Gauss" : "LeastSquares";
}

const char* skew_name(SkewMethod method) {
    switch (method) {
    case SkewMethod::Rotation: return "Rotation";
    case SkewMethod::Projection: return "Projection";
    case SkewMethod::InverseProjection: return "InverseProjection";
    }
    throw std::logic_error("Unknown skew method");
}

class Problem2DSkew : public Problem2D {
public:
    Problem2DSkew(std::shared_ptr<IGrid2D> grid, GradientMethod gradient_method, SkewMethod skew_method)
        : Problem2D(grid), skew_method_(skew_method) {
        if (gradient_method == GradientMethod::Gauss) {
            grad_computer_ = std::make_shared<GaussLinearFvmFaceGradient>(*grid, ecol_);
        } else {
            grad_computer_ = std::make_shared<LeastSquaresFvmFaceGradient>(*grid, ecol_);
        }
    }

    // One matrix and one initial solve; update only the RHS at each correction.
    std::vector<double> solve_with_corrections(size_t n_iter) {
        if (n_iter == 0) {
            return {Problem2D::solve()};
        }

        initialize_geometry();
        const auto b0 = approximate_rhs();
        AmgcMatrixSolver solver;
        solver.set_matrix(corrected_lhs());
        std::fill(u_.begin(), u_.end(), 0.0);
        solver.solve(b0, u_);

        std::vector<double> errors;
        errors.reserve(n_iter);
        for (size_t iter = 0; iter < n_iter; ++iter) {
            auto rhs = corrected_rhs(b0);
            solver.solve(rhs, u_);
            const double error = compute_norm2();
            if (!std::isfinite(error)) {
                throw std::runtime_error("Non-finite correction error");
            }
            errors.push_back(error);
        }
        return errors;
    }

private:
    SkewMethod skew_method_;
    std::shared_ptr<IFvmFaceGradient> grad_computer_;
    std::vector<double> coefficients_;
    std::vector<Vector> a_;

    // Decompose the face normal n = c_prime + a.
    void initialize_geometry() {
        coefficients_.resize(grid_->n_faces());
        a_.resize(grid_->n_faces());
        for (size_t iface = 0; iface < grid_->n_faces(); ++iface) {
            const auto [i, j] = ecol_.tab_face_colloc(iface);
            const Vector cij = ecol_.points[j] - ecol_.points[i];
            const double h = vector_abs(cij);
            if (!(h > 1e-14)) {
                throw std::runtime_error("Coincident collocation points");
            }
            const Vector direction = cij / h;
            const Vector n = grid_->face_normal(iface);
            const double cos_theta = dot_product(n, direction);
            if (!(cos_theta > 1e-12)) {
                throw std::runtime_error("Non-positive or degenerate face orientation");
            }

            double magnitude = 1.0;
            switch (skew_method_) {
            case SkewMethod::Rotation:
                magnitude = 1.0;
                break;
            case SkewMethod::Projection:
                magnitude = cos_theta;
                break;
            case SkewMethod::InverseProjection:
                magnitude = 1.0 / cos_theta;
                break;
            }
            a_[iface] = n - magnitude * direction;
            coefficients_[iface] = magnitude * grid_->face_area(iface) / h;
        }
    }

    CsrMatrix corrected_lhs() const {
        LodMatrix mat(ecol_.size());
        for (size_t iface = 0; iface < grid_->n_faces(); ++iface) {
            const auto [i, j] = ecol_.tab_face_colloc(iface);
            const double v = coefficients_[iface];
            mat.add_value(i, i, v);
            mat.add_value(j, j, v);
            mat.add_value(i, j, -v);
            mat.add_value(j, i, -v);
        }
        for (size_t i : ecol_.face_collocations) {
            mat.set_unit_row(i);
        }
        return mat.to_csr();
    }

    // Dirichlet rows remain unchanged. Interior face contributions have opposite signs.
    std::vector<double> corrected_rhs(const std::vector<double>& b0) const {
        const auto face_gradients = grad_computer_->compute(u_);
        auto rhs = b0;
        for (size_t iface = 0; iface < grid_->n_faces(); ++iface) {
            const auto [i, j] = ecol_.tab_face_colloc(iface);
            const double correction = dot_product(face_gradients[iface], a_[iface]) * grid_->face_area(iface);
            if (i < grid_->n_cells()) {
                rhs[i] += correction;
            }
            if (j < grid_->n_cells()) {
                rhs[j] -= correction;
            }
        }
        return rhs;
    }
};

std::shared_ptr<IGrid2D> load_tetragrid(size_t n) {
    const auto file = "tetragrid_" + std::to_string(n * n) + ".vtk";
    return UnstructuredGrid2D::vtk_read_p(test_directory_file(file), true);
}

class LinearProblem : public Problem2DSkew {
public:
    LinearProblem(std::shared_ptr<IGrid2D> grid, SkewMethod method)
        : Problem2DSkew(grid, GradientMethod::LeastSquares, method) {}

    double exact_solution(Point p) const override { return p.x + 2.0 * p.y + 1.0; }
    double f(Point) const override { return 0.0; }
};

} // namespace

TEST_CASE("Poisson 2D solver, Finite Volume Method", "[poisson2-fvmex]") {
    std::cout << std::endl << "--- [poisson2-fvmex] --- " << std::endl;

    auto grid = UnstructuredGrid2D::vtk_read_p(test_directory_file("tetragrid_500.vtk"), true);
    Problem2D worker(grid);

    // solve and find norm2
    double n2 = worker.solve();

    // save into poisson1_ncells={n_cells}.vtk
    worker.save_vtk("poisson2_fvmex.vtk");

    // CHECK
    CHECK(n2 == Approx(0.0633017).margin(1e-6));
}


TEST_CASE("Poisson 2D: six nonorthogonality corrections", "[poisson2-all-variants]") {
    auto grid = UnstructuredGrid2D::vtk_read_p(test_directory_file("tetragrid_500.vtk"), true);
    Problem2D baseline(grid);
    const double uncorrected = baseline.solve();
    REQUIRE(std::isfinite(uncorrected));
    for (auto g : gradient_methods) {
        for (auto s : skew_methods) {
            CAPTURE(gradient_name(g), skew_name(s));
            Problem2DSkew worker(grid, g, s);
            const auto errors = worker.solve_with_corrections(correction_counts.back());
            CHECK(errors.back() < uncorrected);
            for (size_t k : correction_counts) {
                CHECK(std::isfinite(errors.at(k - 1)));
                std::cout << gradient_name(g) << " " << skew_name(s)
                          << " corrections=" << k << " L2=" << errors.at(k - 1) << std::endl;
            }
        }
    }
    for (auto s : skew_methods) {
        LinearProblem worker(grid, s);
        CHECK(worker.solve_with_corrections(30).back() < 1e-6);
    }
}

TEST_CASE("Poisson 2D: convergence on eight nonorthogonal grids", "[poisson2-convergence]") {
    std::ofstream csv("poisson2_skew_convergence.csv");
    REQUIRE(csv.is_open());
    csv << "n,target_cells,actual_cells,gradient,decomposition,corrections,L2\n";
    csv << std::setprecision(16);
    for (size_t n : resolutions) {
        auto grid = load_tetragrid(n);
        const auto N = grid->n_cells();
        CAPTURE(n, N);
        auto write_row = [&](const char* g, const char* s, size_t k, double error) {
            REQUIRE(std::isfinite(error));
            REQUIRE(error > 0.0);
            csv << n << ',' << n*n << ',' << N << ',' << g << ',' << s << ',' << k << ',' << error << std::endl;
            std::cout << "n=" << n << " N=" << N << " " << g << " " << s
                      << " corrections=" << k << " L2=" << error << std::endl;
        };

        // The same true uncorrected solution is used on all six convergence graphs.
        {
            Problem2D baseline(grid);
            write_row("None", "None", 0, baseline.solve());
        }
        for (auto g : gradient_methods) {
            for (auto s : skew_methods) {
                Problem2DSkew worker(grid, g, s);
                const auto errors = worker.solve_with_corrections(correction_counts.back());
                for (size_t k : correction_counts) {
                    write_row(gradient_name(g), skew_name(s), k, errors.at(k - 1));
                }
            }
        }
    }
}

TEST_CASE("Poisson 2D: export comparison with and without correction", "[poisson2-export-paraview]") {
    auto grid = load_tetragrid(160);
    double e0 = 0.0;
    {
        Problem2D baseline(grid);
        e0 = baseline.solve();
        baseline.save_vtk("poisson2_no_correction.vtk");
    }
    Problem2DSkew corrected(grid, GradientMethod::LeastSquares, SkewMethod::InverseProjection);
    const double e = corrected.solve_with_corrections(5).back();
    CHECK(std::isfinite(e0));
    CHECK(std::isfinite(e));
    CHECK(e < e0);
    corrected.save_vtk("poisson2_with_correction.vtk");
    std::cout << "Without correction: " << e0 << ", with correction: " << e << std::endl;
}


TEST_CASE("Poisson 2D: export comparison on all eight grid levels", "[poisson2-export-all-levels]") {
    for (size_t n : resolutions) {
        auto grid = load_tetragrid(n);
        CAPTURE(n, grid->n_cells());
        const std::string suffix = "_n=" + std::to_string(n) + ".vtk";
        double e0 = 0.0;
        {
            Problem2D baseline(grid);
            e0 = baseline.solve();
            baseline.save_vtk("poisson2_no_correction" + suffix);
        }
        Problem2DSkew corrected(grid, GradientMethod::LeastSquares, SkewMethod::InverseProjection);
        const double e = corrected.solve_with_corrections(5).back();
        CHECK(std::isfinite(e0));
        CHECK(std::isfinite(e));
        CHECK(e < e0);
        corrected.save_vtk("poisson2_with_correction" + suffix);
        std::cout << "n=" << n << " N=" << grid->n_cells()
                  << " no_correction=" << std::setprecision(16) << e0
                  << " with_correction=" << e << std::endl;
    }
}
