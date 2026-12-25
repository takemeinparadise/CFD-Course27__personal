#include "cfd/debug/printer.hpp"
#include "cfd/fvm/fvm_dfdn.hpp"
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
#include <ranges>
#include <cmath>
#include <array>
#include <stdexcept>

using namespace cfd;

namespace {

struct ITestData {
    virtual ~ITestData() = default;
    virtual double exact_solution(Point p) const = 0;
    virtual double lambda(Point p) const = 0;
    virtual double f(Point p) const = 0;
};


enum class LambdaAverage { Arithmetic, Harmonic };

class RadialGrid1D : public Grid1D {
public:
    RadialGrid1D(double r0, double r1, size_t n_cells) : Grid1D(r0, r1, n_cells) {}

    double face_area(size_t iface) const override {
        return 2.0 * M_PI * face_center(iface).x;
    }

    double cell_volume(size_t icell) const override {
        const auto faces = tab_cell_face(icell);
        const double r1 = face_center(faces[0]).x;
        const double r2 = face_center(faces[1]).x;
        return M_PI * (r2 * r2 - r1 * r1);
    }

    Point cell_center(size_t icell) const override {
        const auto faces = tab_cell_face(icell);
        const double r1 = face_center(faces[0]).x;
        const double r2 = face_center(faces[1]).x;
        const double rc = (2.0 / 3.0) * (r2 * r2 * r2 - r1 * r1 * r1) / (r2 * r2 - r1 * r1);
        return Point{rc, 0, 0};
    }
};

class Problem {
public:
    Problem(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data,
            LambdaAverage average = LambdaAverage::Arithmetic, bool log_correction = false)
        : grid_{grid},
          test_data_{test_data},
          lambda_cell_{std::views::iota(0uz, grid_->n_cells()) | std::views::transform([&](size_t icell) {
                           return test_data->lambda(grid_->cell_center(icell));
                       }) |
                       std::ranges::to<std::vector<double>>()},
          lambda_face_{Problem::build_lambda_face(lambda_cell_, grid_, average, log_correction)},
          ecol_(*grid_),
          grad_computer_(std::make_shared<LeastSquaresFvmFaceGradient>(*grid, ecol_)),
          u_(ecol_.size(), 0.0){};

    virtual ~Problem() = default;

    // returns norm2(u - u_exact)
    double solve(size_t n_iters) {
        // 1. build SLAE
        CsrMatrix mat = approximate_lhs();

        // 2. solve SLAE
        AmgcMatrixSolver solver; // iterative SLAE solver
        solver.set_matrix(mat);

        // 3. correction loop
        for (size_t iter = 0; iter < n_iters; ++iter) {
            std::vector<double> rhs = approximate_rhs_skew_corrected(u_);
            solver.solve(rhs, u_);
        }

        // 4. compute norm2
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
            exact[i] = test_data_->exact_solution(grid_->cell_center(i));
        }
        VtkUtils::add_cell_data(exact, "exact", filename);
    }

    std::shared_ptr<const IGrid> grid() const {
        return grid_;
    }

protected:
    const std::shared_ptr<IGrid> grid_;
    const std::shared_ptr<ITestData> test_data_;
    const std::vector<double> lambda_cell_;
    const std::vector<double> lambda_face_;
    const FvmExtendedCollocations ecol_;
    const std::shared_ptr<IFvmFaceGradient> grad_computer_;
    std::vector<double> u_;


    static std::vector<double> build_lambda_face(const std::vector<double>& lambda_cell,
                                                  std::shared_ptr<IGrid> grid,
                                                  LambdaAverage average, bool log_correction) {
        std::vector<double> lambda_face(grid->n_faces());
        for (size_t iface: grid->internal_faces()) {
            const auto [icell, jcell] = grid->tab_face_cell(iface);
            const double li = lambda_cell[icell];
            const double lj = lambda_cell[jcell];
            // Arithmetic or harmonic average (eq. fvm_lambda_ij_2).
            if (average == LambdaAverage::Arithmetic) {
                lambda_face[iface] = 0.5 * (li + lj);
            } else {
                if (!(li > 0.0 && lj > 0.0)) {
                    throw std::runtime_error("Diffusion coefficients must be positive");
                }
                lambda_face[iface] = 2.0 * li * lj / (li + lj);
            }
        }

        constexpr double r0 = 0.05;
        constexpr double tolerance = 1e-10;
        for (size_t iface: grid->boundary_faces()) {
            const auto [minus, plus] = grid->tab_face_cell(iface);
            const size_t icell = (minus == INVALID_INDEX) ? plus : minus;
            lambda_face[iface] = lambda_cell[icell];

            const Point pj = grid->face_center(iface);
            const double rj = std::hypot(pj.x, pj.y);
            // The centre of a chord on the inner circle may lie slightly inside r0.
            // In 1D the face radius equals r0 exactly.
            if (log_correction && rj <= r0 + tolerance) {
                const Point pi = grid->cell_center(icell);
                const double ri = std::hypot(pi.x, pi.y);
                const double h = vector_abs(pj - pi);
                if (!(rj > 0.0 && ri > rj && h > 0.0)) {
                    throw std::runtime_error("Invalid radii for logarithmic correction");
                }
                lambda_face[iface] *= h / (rj * std::log(ri / rj));
            }
        }
        return lambda_face;
    }

    virtual CsrMatrix approximate_lhs() const {
        LodMatrix mat(ecol_.size());

        // all faces
        for (size_t iface = 0; iface < grid_->n_faces(); ++iface) {
            auto [icolloc, jcolloc] = ecol_.tab_face_colloc(iface);
            Point xi = ecol_.points[icolloc];
            Point xj = ecol_.points[jcolloc];
            double h = vector_abs(xj - xi);

            // skew method: rotate
            double cbs = 1.0;

            double v = cbs * lambda_face_[iface] * grid_->face_area(iface) / h;
            mat.add_value(icolloc, icolloc, v);
            mat.add_value(jcolloc, jcolloc, v);
            mat.add_value(icolloc, jcolloc, -v);
            mat.add_value(jcolloc, icolloc, -v);
        }

        // boundary fix: dirichlet
        for (size_t icolloc: ecol_.face_collocations) {
            mat.set_unit_row(icolloc);
        }
        return mat.to_csr();
    }

    virtual std::vector<double> approximate_rhs_skew_corrected(const std::vector<double>& u) const {
        // init
        std::vector<double> rhs(ecol_.size(), 0.0);

        // skew
        std::vector<Vector> gradu = grad_computer_->compute(u);
        for (size_t iface = 0; iface < grid_->n_faces(); ++iface) {
            auto [i, j] = ecol_.tab_face_colloc(iface);
            double area = grid_->face_area(iface);
            Vector cij = ecol_.points[j] - ecol_.points[i];

            // skew method: rotate
            Vector c = cij / vector_abs(cij);

            Vector a = grid_->face_normal(iface) - c;
            double val = dot_product(gradu[iface], a) * area;
            rhs[i] += val;
            rhs[j] -= val;
        }

        // boundary: dirichlet
        for (size_t iface: grid_->boundary_faces()) {
            // linear index of boundary collocation point
            size_t icolloc = ecol_.boundary_colloc(iface);
            rhs[icolloc] = test_data_->exact_solution(grid_->face_center(iface));
        }
        return rhs;
    }

    double compute_norm2() const {
        double norm2 = 0;
        double full_area = 0;
        for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
            double diff = u_[icell] - test_data_->exact_solution(grid_->cell_center(icell));
            norm2 += grid_->cell_volume(icell) * diff * diff;
            full_area += grid_->cell_volume(icell);
        }
        return std::sqrt(norm2 / full_area);
    }
};

// TEST data: logarithmic function in r=[0.05, 1.05]
struct TestDataRadial : public ITestData {
    double lambda(Point p) const override {
        double r = std::hypot(p.x, p.y);
        return (r < RMID) ? LAMBDA0 : LAMBDA1;
    }

    double exact_solution(Point p) const override {
        static constexpr double B = std::log(RMID / R0) / LAMBDA0 + std::log(R1 / RMID) / LAMBDA1;
        double r = std::hypot(p.x, p.y);
        double a = 1.0;
        double b = 0.0;
        if (r < RMID) {
            return a + (b - a) / (B * LAMBDA0) * std::log(r / R0);
        } else {
            return b + (b - a) / (B * LAMBDA1) * std::log(r / R1);
        }
    }

    double f(Point) const override {
        return 0.0;
    }

private:
    static constexpr double R0 = 0.05;
    static constexpr double R1 = 1.05;
    static constexpr double RMID = (R0 + R1) / 2.0;
    static constexpr double LAMBDA0 = 10.0;
    static constexpr double LAMBDA1 = 1.0;
};


const std::array<size_t, 7> target_cells_2d = {200, 500, 1000, 5000, 10000, 50000, 100000};
const std::array<size_t, 8> cells_1d = {10, 50, 100, 500, 1000, 5000, 10000, 20000};

void run_2d_case(const std::string& variant, LambdaAverage average, bool log_correction) {
    auto data = std::make_shared<TestDataRadial>();
    std::ofstream csv("radial2d_" + variant + ".csv");
    REQUIRE(csv.is_open());
    csv << "target_cells,actual_cells,L2\n" << std::setprecision(16);
    for (size_t target: target_cells_2d) {
        const auto file = "radial_" + std::to_string(target) + ".vtk";
        auto grid = UnstructuredGrid2D::vtk_read_p(test_directory_file(file), true);
        Problem worker(grid, data, average, log_correction);
        const double error = worker.solve(10);
        CAPTURE(variant, target, grid->n_cells());
        CHECK(std::isfinite(error));
        CHECK(error >= 0.0);
        csv << target << ',' << grid->n_cells() << ',' << error << std::endl;
        std::cout << variant << " target=" << target << " N=" << grid->n_cells()
                  << " L2=" << std::setprecision(16) << error << std::endl;
        worker.save_vtk("radial2d_" + variant + "_N=" + std::to_string(target) + ".vtk");
    }
}

void run_1d_case(const std::string& variant, LambdaAverage average, bool log_correction) {
    auto data = std::make_shared<TestDataRadial>();
    std::ofstream csv("radial1d_" + variant + ".csv");
    REQUIRE(csv.is_open());
    csv << "n_cells,L2\n" << std::setprecision(16);
    for (size_t n: cells_1d) {
        auto grid = std::make_shared<RadialGrid1D>(0.05, 1.05, n);
        Problem worker(grid, data, average, log_correction);
        // Collocation points are aligned in radial 1D, no additional skew iterations.
        const double error = worker.solve(1);
        CAPTURE(variant, n);
        CHECK(std::isfinite(error));
        CHECK(error >= 0.0);
        csv << n << ',' << error << std::endl;
        std::cout << variant << " n=" << n << " L2=" << std::setprecision(16) << error << std::endl;
        worker.save_vtk("radial1d_" + variant + "_n=" + std::to_string(n) + ".vtk");
    }
}

// Expose the face coefficient only for verification of the new options.
class VerificationProblem : public Problem {
public:
    using Problem::Problem;
    double face_lambda(size_t iface) const { return lambda_face_.at(iface); }
};

} // namespace

TEST_CASE("Poisson 2D solver for radial problem, Finite Volume Method", "[poisson-log-fvm-2d]") {
    std::cout << std::endl << "--- [poisson-log-fvm-2d] --- " << std::endl;
    auto test_data = std::make_shared<TestDataRadial>();

    auto grid = UnstructuredGrid2D::vtk_read_p(test_directory_file("radial_500.vtk"), true);
    Problem worker(grid, test_data);

    // solve and find norm2
    double n2 = worker.solve(10);

    // save into vtk
    worker.save_vtk("poisson_log_fvm.vtk");

    // CHECK
    CHECK(n2 == Approx(0.0205646191).margin(1e-6));
}

TEST_CASE("Radial 2D: arithmetic mean", "[radial-2d-arithmetic][radial-2d]") {
    run_2d_case("arithmetic", LambdaAverage::Arithmetic, false);
}

TEST_CASE("Radial 2D: arithmetic mean and logarithmic correction", "[radial-2d-arithmetic-log][radial-2d]") {
    run_2d_case("arithmetic_log", LambdaAverage::Arithmetic, true);
}

TEST_CASE("Radial 2D: harmonic mean", "[radial-2d-harmonic][radial-2d]") {
    run_2d_case("harmonic", LambdaAverage::Harmonic, false);
}

TEST_CASE("Radial 2D: harmonic mean and logarithmic correction", "[radial-2d-harmonic-log][radial-2d]") {
    run_2d_case("harmonic_log", LambdaAverage::Harmonic, true);
}

TEST_CASE("Radial 1D: arithmetic mean", "[radial-1d-arithmetic][radial-1d]") {
    run_1d_case("arithmetic", LambdaAverage::Arithmetic, false);
}

TEST_CASE("Radial 1D: arithmetic mean and logarithmic correction", "[radial-1d-arithmetic-log][radial-1d]") {
    run_1d_case("arithmetic_log", LambdaAverage::Arithmetic, true);
}

TEST_CASE("Radial 1D: harmonic mean", "[radial-1d-harmonic][radial-1d]") {
    run_1d_case("harmonic", LambdaAverage::Harmonic, false);
}

TEST_CASE("Radial 1D: harmonic mean and logarithmic correction", "[radial-1d-harmonic-log][radial-1d]") {
    run_1d_case("harmonic_log", LambdaAverage::Harmonic, true);
}

TEST_CASE("Radial grid geometry and face coefficient verification", "[radial-verification]") {
    const auto grid=std::make_shared<RadialGrid1D>(0.05,1.05,10);
    const auto data=std::make_shared<TestDataRadial>();
    VerificationProblem a(grid,data,LambdaAverage::Arithmetic,false);
    VerificationProblem h(grid,data,LambdaAverage::Harmonic,false);
    VerificationProblem al(grid,data,LambdaAverage::Arithmetic,true);
    VerificationProblem hl(grid,data,LambdaAverage::Harmonic,true);
    CHECK(grid->face_area(0)==Approx(2.0*M_PI*0.05));
    double volume=0.0;
    for(size_t i=0;i<grid->n_cells();++i) volume+=grid->cell_volume(i);
    CHECK(volume==Approx(M_PI*(1.05*1.05-0.05*0.05)));
    REQUIRE(grid->n_cells()==10);
    CHECK(a.face_lambda(5)==Approx(5.5));
    CHECK(h.face_lambda(5)==Approx(20.0/11.0));
    CHECK(a.face_lambda(0)==Approx(10.0));
    CHECK(h.face_lambda(0)==Approx(10.0));
    const double ri=grid->cell_center(0).x, rj=grid->face_center(0).x;
    const double expected=10.0*(ri-rj)/(rj*std::log(ri/rj));
    CHECK(al.face_lambda(0)==Approx(expected));
    CHECK(hl.face_lambda(0)==Approx(expected));
    CHECK(al.face_lambda(10)==Approx(1.0));
    CHECK(hl.face_lambda(10)==Approx(1.0));

    auto grid_2d=UnstructuredGrid2D::vtk_read_p(test_directory_file("radial_500.vtk"),true);
    Problem arithmetic(grid_2d,data,LambdaAverage::Arithmetic,false);
    Problem harmonic(grid_2d,data,LambdaAverage::Harmonic,false);
    Problem harmonic_log(grid_2d,data,LambdaAverage::Harmonic,true);
    const double e0=arithmetic.solve(10);
    const double e1=harmonic.solve(10);
    const double e2=harmonic_log.solve(10);
    CHECK(e0==Approx(0.0205646191).margin(1e-6));
    CHECK(std::isfinite(e1));
    CHECK(std::isfinite(e2));
    std::cout<<"Original 2D grid N="<<grid_2d->n_cells()<<" arithmetic="<<e0
             <<" harmonic="<<e1<<" harmonic_log="<<e2<<std::endl;
}

TEST_CASE("Radial 2D: additional coarse mesh", "[radial-2d-coarse380]") {
    auto data = std::make_shared<TestDataRadial>();
    auto grid = UnstructuredGrid2D::vtk_read_p(test_directory_file("radial_380.vtk"), true);
    std::ofstream csv("radial2d_coarse380.csv");
    REQUIRE(csv.is_open());
    csv << "variant,target_cells,actual_cells,L2\n" << std::setprecision(16);
    auto run = [&](const std::string& name, LambdaAverage average, bool log_correction) {
        Problem worker(grid, data, average, log_correction);
        double error = worker.solve(10);
        CAPTURE(name, grid->n_cells());
        CHECK(std::isfinite(error));
        CHECK(error >= 0.0);
        csv << name << ",380," << grid->n_cells() << ',' << error << std::endl;
        worker.save_vtk("radial2d_" + name + "_N=380.vtk");
    };
    run("arithmetic", LambdaAverage::Arithmetic, false);
    run("harmonic", LambdaAverage::Harmonic, false);
    run("harmonic_log", LambdaAverage::Harmonic, true);
}

TEST_CASE("Radial 2D: additional coarse mesh 300", "[radial-2d-coarse300]") {
    auto data = std::make_shared<TestDataRadial>();
    auto grid = UnstructuredGrid2D::vtk_read_p(test_directory_file("radial_300.vtk"), true);
    std::ofstream csv("radial2d_coarse300.csv");
    REQUIRE(csv.is_open());
    csv << "variant,target_cells,actual_cells,L2\n" << std::setprecision(16);
    auto run = [&](const std::string& name, LambdaAverage average, bool log_correction) {
        Problem worker(grid, data, average, log_correction);
        double error = worker.solve(10);
        CAPTURE(name, grid->n_cells());
        CHECK(std::isfinite(error));
        CHECK(error >= 0.0);
        csv << name << ",300," << grid->n_cells() << ',' << error << std::endl;
        worker.save_vtk("radial2d_" + name + "_N=300.vtk");
    };
    run("arithmetic", LambdaAverage::Arithmetic, false);
    run("arithmetic_log", LambdaAverage::Arithmetic, true);
    run("harmonic", LambdaAverage::Harmonic, false);
    run("harmonic_log", LambdaAverage::Harmonic, true);
}
