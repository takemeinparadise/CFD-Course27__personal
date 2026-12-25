#include <fstream>
#include <filesystem>
#include "cfd/grid/grid1d.hpp"
#include "cfd/grid/regular_grid2d.hpp"
#include "cfd/grid/vtk.hpp"
#include "cfd/mat/csrmat.hpp"
#include "cfd/mat/lodmat.hpp"
#include "cfd/mat/sparse_matrix_solver.hpp"
#include "cfd27_test.hpp"

using namespace cfd;

///////////////////////////////////////////////////////////////////////////////
// Poisson 1D solver
///////////////////////////////////////////////////////////////////////////////

namespace {

class Problem {
public:
    // u(x) = sin(10*x^2)
    double exact_solution(Point p) const {
        double x = p.x;
        return sin(10 * x * x);
    }

    // -d^2 u(x)/d x^2
    double rhs(Point p) const {
        double x = p.x;
        return 400 * x * x * sin(10 * x * x) - 20 * cos(10 * x * x);
    }

    // 0 - Dirichlet, 1 - Neumann first order, 2 - Neumann second order
    Problem(size_t n_cells, int order = 0) : grid_(0, 1, n_cells), order_(order) {}

    // returns norm2(u - u_exact)
    double solve() {
        // 1. build SLAE
        CsrMatrix mat = approximate_lhs();
        std::vector<double> rhs = approximate_rhs();

        // 2. solve SLAE
        AmgcMatrixSolver solver;
        solver.set_matrix(mat);
        solver.solve(rhs, u_);

        // 3. compute norm2
        return compute_norm2();
    }

    // saves numerical and exact solution into the vtk format
    void save_vtk(const std::string& filename) {
        // save grid
        grid_.save_vtk(filename);

        // save numerical solution
        VtkUtils::add_point_data(u_, "numerical", filename);

        // save exact solution
        std::vector<double> exact(grid_.n_points());
        for (size_t i = 0; i < grid_.n_points(); ++i) {
            exact[i] = exact_solution(grid_.point(i));
        }
        VtkUtils::add_point_data(exact, "exact", filename);
    }

private:
    const Grid1D grid_;
    const int order_;
    std::vector<double> u_;

    CsrMatrix approximate_lhs() const {
        // constant h = x[1] - x[0]
        double h = grid_.point(1).x - grid_.point(0).x;

        // fill using 'easy-to-construct' sparse matrix format
        LodMatrix mat(grid_.n_points());
        // internal
        double diag = 2.0 / h / h;
        double nondiag = -1.0 / h / h;
        for (size_t i = 1; i < grid_.n_points() - 1; ++i) {
            mat.add_value(i, i - 1, nondiag);
            mat.add_value(i, i + 1, nondiag);
            mat.add_value(i, i, diag);
        }
        // bc
        if (order_ == 0) {
            mat.add_value(0, 0, 1);
        } else if (order_ == 1) {
            mat.add_value(0, 0, 1.0 / h);
            mat.add_value(0, 1, -1.0 / h);
        } else {
            mat.add_value(0, 0, 1.0 / (h * h));
            mat.add_value(0, 1, -1.0 / (h * h));
        }
        mat.add_value(grid_.n_points() - 1, grid_.n_points() - 1, 1);

        // return 'easy-to-use' sparse matrix format
        return mat.to_csr();
    }

    std::vector<double> approximate_rhs() const {
        std::vector<double> ret(grid_.n_points());
        // internal
        for (size_t i = 1; i < grid_.n_points() - 1; ++i) {
            ret[i] = rhs(grid_.point(i));
        }
        // bc
        double x = grid_.point(0).x;
        double h = grid_.point(1).x - x;
        double q_a = 20 * x * cos(10 * x * x);
        if (order_ == 0) {
            ret[0] = exact_solution(grid_.point(0));
        } else if (order_ == 1) {
            ret[0] = -q_a;
        } else {
            ret[0] = -q_a / h + rhs(grid_.point(0)) / 2;
        }
        ret[grid_.n_points() - 1] = exact_solution(grid_.point(grid_.n_points() - 1));

        return ret;
    }

    double compute_norm2() const {
        // weights
        double h = grid_.point(1).x - grid_.point(0).x;
        std::vector<double> w(grid_.n_points(), h);
        w[0] = w[grid_.n_points() - 1] = h / 2;

        // sum
        double sum = 0;
        for (size_t i = 0; i < grid_.n_points(); ++i) {
            double diff = u_[i] - exact_solution(grid_.point(i));
            sum += w[i] * diff * diff;
        }

        double len = grid_.point(grid_.n_points() - 1).x - grid_.point(0).x;
        return std::sqrt(sum / len);
    }
};
} // namespace

TEST_CASE("Poisson 1D solver, Finite Difference Method", "[poisson1-fdm]") {
    std::cout << std::endl << "--- [poisson1-fdm] --- " << std::endl;

    // precalculated norm2 results for some n_cells values
    // used for CHECK procedures
    std::map<size_t, double> norm2_for_compare{
        {10, 0.179124},
        {100, 0.00158055},
        {1000, 1.57849e-05},
    };

    // loop over n_cells value
    for (size_t n_cells: {10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000, 500000, 1000000, 1500000, 3000000, 5000000, 10000000, 20000000}) {
        // build test solver
        Problem problem(n_cells);

        // solve and find norm2
        double n2 = problem.solve();

        // save into poisson1_ncells={n_cells}.vtk
        if (n_cells <= 50000) {
            problem.save_vtk(std::format("/app/results/task_lec2_3_1/point 1/poisson1_fdm_n={}.vtk", n_cells));
        }

        // print (N_CELLS, NORM2) table entry
        std::cout << n_cells << " " << n2 << std::endl;

        // CHECK if result for this n_cells
        // presents in the norm2_for_compare dictionary
        auto found = norm2_for_compare.find(n_cells);
        if (found != norm2_for_compare.end()) {
            CHECK(n2 == Approx(found->second).margin(1e-6));
        }
    }
}

TEST_CASE("Poisson 1D solver, Neumann boundary", "[poisson1-fdm-neumann]") {
    std::cout << "N L2_first L2_second" << std::endl;
    for (size_t n_cells: {10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000}) {
        Problem first(n_cells, 1);
        Problem second(n_cells, 2);
        double e1 = first.solve();
        double e2 = second.solve();
        first.save_vtk(std::format("/app/results/task_lec2_3_1/point 2/neumann_first_n={}.vtk", n_cells));
        second.save_vtk(std::format("/app/results/task_lec2_3_1/point 2/neumann_second_n={}.vtk", n_cells));
        std::cout << std::format("{} {:.12e} {:.12e}", n_cells, e1, e2) << std::endl;
        CHECK(std::isfinite(e1));
        CHECK(std::isfinite(e2));
    }
}

namespace {

class Problem2D {
public:
    Problem2D(size_t nx, size_t ny) : grid_(0, 1, 0, 1, nx, ny) {}

    double exact_solution(Point p) const {
        return sin(10 * p.x * p.x) * cos(5 * p.y + 1);
    }

    double rhs(Point p) const {
        double x = p.x;
        double y = p.y;
        return ((400 * x * x + 25) * sin(10 * x * x) - 20 * cos(10 * x * x))
            * cos(5 * y + 1);
    }

    double solve() {
        CsrMatrix mat = approximate_lhs();
        std::vector<double> rhs = approximate_rhs();
        AmgcMatrixSolver solver(1000, 1e-12);
        solver.set_matrix(mat);
        solver.solve(rhs, u_);
        return compute_norm2();
    }

    void save_vtk(const std::string& filename) {
        grid_.save_vtk(filename);
        VtkUtils::add_point_data(u_, "numerical", filename);
        std::vector<double> exact(grid_.n_points());
        for (size_t k = 0; k < grid_.n_points(); ++k) {
            exact[k] = exact_solution(grid_.point(k));
        }
        VtkUtils::add_point_data(exact, "exact", filename);
    }

private:
    const RegularGrid2D grid_;
    std::vector<double> u_;

    CsrMatrix approximate_lhs() const {
        double hx = grid_.Lx() / static_cast<double>(grid_.nx());
        double hy = grid_.Ly() / static_cast<double>(grid_.ny());
        double ax = 1.0 / (hx * hx);
        double ay = 1.0 / (hy * hy);
        LodMatrix mat(grid_.n_points());
        for (size_t k = 0; k < grid_.n_points(); ++k) {
            auto [i, j] = grid_.to_split_point_index(k);
            if (i == 0 || i == grid_.nx() || j == 0 || j == grid_.ny()) {
                mat.add_value(k, k, 1.0);
            } else {
                mat.add_value(k, grid_.to_linear_point_index({i - 1, j}), -ax);
                mat.add_value(k, grid_.to_linear_point_index({i + 1, j}), -ax);
                mat.add_value(k, grid_.to_linear_point_index({i, j - 1}), -ay);
                mat.add_value(k, grid_.to_linear_point_index({i, j + 1}), -ay);
                mat.add_value(k, k, 2 * ax + 2 * ay);
            }
        }
        return mat.to_csr();
    }

    std::vector<double> approximate_rhs() const {
        std::vector<double> ret(grid_.n_points());
        for (size_t k = 0; k < grid_.n_points(); ++k) {
            auto [i, j] = grid_.to_split_point_index(k);
            Point p = grid_.point(k);
            if (i == 0 || i == grid_.nx() || j == 0 || j == grid_.ny()) {
                ret[k] = exact_solution(p);
            } else {
                ret[k] = rhs(p);
            }
        }
        return ret;
    }

    double compute_norm2() const {
        double hx = grid_.Lx() / static_cast<double>(grid_.nx());
        double hy = grid_.Ly() / static_cast<double>(grid_.ny());
        double sum = 0;
        for (size_t k = 0; k < grid_.n_points(); ++k) {
            auto [i, j] = grid_.to_split_point_index(k);
            double w = hx * hy;
            if (i == 0 || i == grid_.nx()) w /= 2;
            if (j == 0 || j == grid_.ny()) w /= 2;
            double diff = u_[k] - exact_solution(grid_.point(k));
            sum += w * diff * diff;
        }
        return sqrt(sum / (grid_.Lx() * grid_.Ly()));
    }
};
}

TEST_CASE("Poisson 2D solver, Finite Difference Method", "[poisson2-fdm]") {
    std::cout << "n NCells L2 order" << std::endl;
    double prev = 0;
    size_t prev_n = 0;
    std::vector<double> grid_sizes, errors;
    for (size_t n: {10, 20, 40, 80, 160, 320, 640, 1000}) {
        Problem2D problem(n, n);
        double e = problem.solve();
        double order = prev > 0 ? log(prev / e) / log(static_cast<double>(n) / static_cast<double>(prev_n)) : 0;
        std::cout << std::format("{} {} {:.12e} {:.8f}", n, n * n, e, order) << std::endl;
        CHECK(std::isfinite(e));
        if (n >= 80) {
            CHECK(order == Approx(2.0).margin(0.1));
        }
        auto name = std::format("poisson2_fdm_n={}.vtk", n);
        auto tmp = std::filesystem::temp_directory_path() / name;
        problem.save_vtk(tmp.string());
        std::filesystem::copy_file(tmp, std::filesystem::path("/app/results/task_lec2_3_1/point 3") / name,
                                   std::filesystem::copy_options::overwrite_existing);
        std::filesystem::remove(tmp);
        grid_sizes.push_back(static_cast<double>(n));
        errors.push_back(e);
        prev = e;
        prev_n = n;
    }
    // Save the convergence curve as a VTK polyline for ParaView Plot Data.
    std::ofstream vtk("/app/results/task_lec2_3_1/point 3/poisson2_convergence.vtk");
    if (!vtk) throw std::runtime_error("Cannot write convergence VTK");
    size_t count = grid_sizes.size();
    vtk << "# vtk DataFile Version 3.0\nPoisson convergence\nASCII\nDATASET POLYDATA\n";
    vtk << "POINTS " << count << " double\n";
    for (double n: grid_sizes) vtk << std::format("{:.15e} 0 0\n", log10(n));
    vtk << "LINES 1 " << count + 1 << "\n" << count;
    for (size_t i = 0; i < count; ++i) vtk << " " << i;
    vtk << "\nPOINT_DATA " << count << "\n";
    auto write_scalar = [&](const std::string& name, const std::vector<double>& values) {
        vtk << "SCALARS " << name << " double 1\nLOOKUP_TABLE default\n";
        for (double value: values) vtk << std::format("{:.15e}\n", value);
    };
    std::vector<double> log_n, log_errors, order2, ncells;
    for (size_t i = 0; i < count; ++i) {
        log_n.push_back(log10(grid_sizes[i]));
        log_errors.push_back(log10(errors[i]));
        order2.push_back(log10(errors.back()) - 2 * (log_n.back() - log10(grid_sizes.back())));
        ncells.push_back(grid_sizes[i] * grid_sizes[i]);
    }
    write_scalar("n", grid_sizes);
    write_scalar("NCells", ncells);
    write_scalar("L2", errors);
    write_scalar("log10_sqrtN", log_n);
    write_scalar("log10_L2", log_errors);
    write_scalar("order_2", order2);
}

