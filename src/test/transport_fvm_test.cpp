#include "cfd/fvm/fvm_extended_collocations.hpp"
#include "cfd/fvm/fvm_gradient.hpp"
#include "cfd/geom/point.hpp"
#include "cfd/grid/grid1d.hpp"
#include "cfd/grid/regular_grid2d.hpp"
#include "cfd/grid/ring_grid.hpp"
#include "cfd/grid/unstructured_grid2d.hpp"
#include "cfd/grid/vtk.hpp"
#include "cfd/mat/csrmat.hpp"
#include "cfd/mat/lodmat.hpp"
#include "cfd/mat/nonlinear_solver.hpp"
#include "cfd/mat/sparse_matrix_solver.hpp"
#include "cfd27_test.hpp"
#include "utils/tvd_limiter.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

using namespace cfd;

namespace {

class ITestData {
public:
    virtual ~ITestData() = default;
    virtual Vector velocity(Point p) const = 0;
    virtual double init_solution(Point x) const = 0;
    virtual double exact_solution(Point p, double t) const {
        return init_solution(p - t * velocity(p));
    }
};

class BaseProblem {
public:
    virtual ~BaseProblem() = default;
    BaseProblem(std::shared_ptr<IGrid> grid, double dt, std::shared_ptr<ITestData> test_data)
        : grid_(grid),
          ecol_(*grid_),
          grad_computer_(std::make_shared<GaussLinearFvmCellGradient>(*grid_, ecol_)),
          dt_(dt),
          test_data_(test_data),
          u_(ecol_.size(), 0.0),
          un_(grid_->n_faces(), 0.0) {
        for (size_t icolloc = 0; icolloc < ecol_.size(); ++icolloc) {
            u_[icolloc] = test_data_->init_solution(ecol_.points[icolloc]);
        }
        for (size_t iface = 0; iface < grid_->n_faces(); ++iface) {
            Point p = grid_->face_center(iface);
            Vector n_ij = grid_->face_normal(iface);
            un_[iface] = dot_product(test_data_->velocity(p), n_ij);
        }
        update_bc();
    }
    void step() {
        time_ += dt_;
        impl_step();
    }
    void save_vtk(const std::string& filename) const {
        grid_->save_vtk(filename);
        VtkUtils::add_cell_data(u_, "numerical", filename, grid_->n_cells());
        std::vector<double> exact(grid_->n_cells());
        for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
            exact[icell] = test_data_->exact_solution(grid_->cell_center(icell), time_);
        }
        VtkUtils::add_cell_data(exact, "exact", filename, grid_->n_cells());
    }
    double current_time() const {
        return time_;
    }
    double compute_norm2() const {
        double norm2 = 0.0;
        double full_vol = 0.0;
        for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
            double diff = u_[icell] - test_data_->exact_solution(grid_->cell_center(icell), time_);
            double vol = grid_->cell_volume(icell);
            norm2 += vol * pow2(diff);
            full_vol += vol;
        }
        return std::sqrt(norm2 / full_vol);
    }
    double compute_norm1() const {
        double norm1 = 0.0;
        double full_vol = 0.0;
        for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
            double diff = u_[icell] - test_data_->exact_solution(grid_->cell_center(icell), time_);
            double vol = grid_->cell_volume(icell);
            norm1 += vol * std::abs(diff);
            full_vol += vol;
        }
        return norm1 / full_vol;
    }
    double compute_local_max(Point center, double radius) const {
        double u_max = std::numeric_limits<double>::lowest();
        for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
            Point p = grid_->cell_center(icell);
            if (vector_abs(p - center) < radius) {
                u_max = std::max(u_max, u_[icell]);
            }
        }
        return u_max;
    }
protected:
    std::shared_ptr<IGrid> grid_;
    const FvmExtendedCollocations ecol_;
    const std::shared_ptr<IFvmCellGradient> grad_computer_;
    const double dt_;
    const std::shared_ptr<ITestData> test_data_;
    std::vector<double> u_;
    std::vector<double> un_;
    double time_ = 0.0;
    void update_bc() {
        for (size_t iface: grid_->boundary_faces()) {
            size_t icol = ecol_.boundary_colloc(iface);
            u_[icol] = test_data_->exact_solution(grid_->face_center(iface), time_);
        }
    }
    template<Limiter L>
    std::vector<double> compute_face_fluxes(const std::vector<double>& u) const {
        std::vector<Vector> grad;
        if constexpr (L != Limiter::UPWIND && L != Limiter::CENTRAL) {
            grad = grad_computer_->compute(u);
        }
        std::vector<double> fluxes(grid_->n_faces(), 0.0);
        for (size_t iface = 0; iface < grid_->n_faces(); ++iface) {
            auto [left, right] = ecol_.tab_face_colloc(iface);
            double un = un_[iface];
            if (un < 0) {
                std::swap(left, right);
            }
            if constexpr (L == Limiter::CENTRAL) {
                if (!ecol_.is_internal_colloc(left) || !ecol_.is_internal_colloc(right)) {
                    const size_t boundary = ecol_.is_internal_colloc(left) ? right : left;
                    fluxes[iface] = un * u[boundary];
                    continue;
                }
            }
            double r = 0;
            if (!grad.empty() && ecol_.is_internal_colloc(left) && ecol_.is_internal_colloc(right)) {
                Vector ci = ecol_.points[left];
                Vector cj = ecol_.points[right];
                double u_prev = u[right] - 2 * dot_product(cj - ci, grad[left]);
                r = compute_slope_ratio(u_prev, u[left], u[right]);
            }
            double phi = limiter<L>(r);
            double f_i = u[left];
            double f_j = u[right];
            fluxes[iface] = un * (f_i + 0.5 * phi * (f_j - f_i));
        }
        return fluxes;
    }
    virtual void impl_step() = 0;
};

template<Limiter L>
class ExplicitSolver : public BaseProblem {
public:
    ExplicitSolver(std::shared_ptr<IGrid> grid, double dt, std::shared_ptr<ITestData> data)
        : BaseProblem(grid, dt, data) {}
private:
    virtual void impl_step() override {
        std::vector<double> fluxes = compute_face_fluxes<L>(u_);
        for (size_t iface = 0; iface < grid_->n_faces(); ++iface) {
            auto [cell_left, cell_right] = grid_->tab_face_cell(iface);
            double f = fluxes[iface] * grid_->face_area(iface);
            if (cell_left != INVALID_INDEX) {
                u_[cell_left] -= dt_ / grid_->cell_volume(cell_left) * f;
            }
            if (cell_right != INVALID_INDEX) {
                u_[cell_right] += dt_ / grid_->cell_volume(cell_right) * f;
            }
        }
        update_bc();
    }
};



template<Limiter L>
// Добавила недостающие схемы для построения профиля течения, в 2 задании у него это не написано, но на защите сказал, что хотел бы увидеть.
// В основном спрашивал про функции в классе неявного решателя: что за матрицы, как выглядят и тд
class ThetaScheme_UpwindPreconditioner : public BaseProblem {
    constexpr static double ITERATION_EPS = 1e-6;
    constexpr static size_t SOLVER_MAX_ITER = 100;
    constexpr static double SOLVER_EPS = 1e-8;
    constexpr static size_t MAX_ITER = 100;
public:
    ThetaScheme_UpwindPreconditioner(std::shared_ptr<IGrid> grid, double dt, double theta,
                                     std::shared_ptr<ITestData> test_data)
        : BaseProblem(grid, dt, test_data),
          theta_(theta),
          E_(init_build_e()),
          L_(init_build_l()),
          B_(init_build_b()), solver_(SOLVER_MAX_ITER, SOLVER_EPS) {
        solver_.set_matrix(B_.to_csr());
    }
private:
    const double theta_;
    const LodMatrix E_;
    const LodMatrix L_;
    const LodMatrix B_;
    AmgcMatrixSolver solver_;
    void impl_step() override {
        std::vector<double> rhs = build_rhs(u_);
        update_bc();

        double r;
        for (size_t iter = 0; iter <= MAX_ITER; ++iter) {
            std::vector<double> residual = compute_residual(rhs, u_);
            r = compute_residual_norm2(residual);
            if (r < ITERATION_EPS) {
                return;
            }
            if (iter == MAX_ITER) {
                break;
            }
            std::vector<double> delta(u_.size(), 0.0);
            solver_.solve(residual, delta);
            for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
                u_[icell] += delta[icell];
            }
        }
        throw std::runtime_error("Max iteration reached with r = " + std::to_string(r));
    }
    LodMatrix init_build_e() const {
        LodMatrix ret(ecol_.size());
        for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
            ret.set_value(icell, icell, grid_->cell_volume(icell));
        }
        for (size_t iface: grid_->boundary_faces()) {
            size_t icol = ecol_.boundary_colloc(iface);
            ret.set_value(icol, icol, 1.0);
        }
        return ret;
    }
    LodMatrix init_build_l() const {
        LodMatrix ret(ecol_.size());
        for (size_t iface = 0; iface < grid_->n_faces(); ++iface) {
            auto [left, right] = ecol_.tab_face_colloc(iface);
            double un = un_[iface];
            if (un < 0) {
                std::swap(left, right);
                un = -un;
            }
            double v = un * grid_->face_area(iface);
            if (ecol_.is_internal_colloc(left)) {
                ret.add_value(left, left, -v);
            }
            if (ecol_.is_internal_colloc(right)) {
                ret.add_value(right, left, v);
            }
        }
        return ret;
    }
    LodMatrix init_build_b() const {
        auto ret = LodMatrix::sum(1.0, -dt_ * theta_, E_, L_);
        for (size_t iface: grid_->boundary_faces()) {
            size_t icol = ecol_.boundary_colloc(iface);
            ret.set_unit_row(icol);
        }
        return ret;
    }
    std::vector<double> compute_ku(const std::vector<double>& u) const {
        std::vector<double> ret(ecol_.size(), 0.0);
        std::vector<double> fluxes = compute_face_fluxes<L>(u);
        for (size_t iface = 0; iface < grid_->n_faces(); ++iface) {
            auto [cell_left, cell_right] = grid_->tab_face_cell(iface);
            double f = fluxes[iface] * grid_->face_area(iface);
            if (cell_left != INVALID_INDEX) {
                ret[cell_left] -= f;
            }
            if (cell_right != INVALID_INDEX) {
                ret[cell_right] += f;
            }
        }
        return ret;
    }
    std::vector<double> build_rhs(const std::vector<double>& u_old) const {
        std::vector<double> ret = E_.mult_vec(u_old);
        std::vector<double> ku = compute_ku(u_old);
        for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
            ret[icell] += dt_ * (1.0 - theta_) * ku[icell];
        }
        for (size_t iface: grid_->boundary_faces()) {
            size_t icol = ecol_.boundary_colloc(iface);
            ret[icol] = test_data_->exact_solution(grid_->face_center(iface), time_);
        }
        return ret;
    }
    std::vector<double> compute_residual(const std::vector<double>& rhs, const std::vector<double>& u) const {
        std::vector<double> eu = E_.mult_vec(u);
        std::vector<double> ku = compute_ku(u);
        std::vector<double> ret(ecol_.size(), 0.0);
        for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
            ret[icell] = rhs[icell] - eu[icell] + dt_ * theta_ * ku[icell];
        }
        for (size_t iface: grid_->boundary_faces()) {
            size_t icol = ecol_.boundary_colloc(iface);
            ret[icol] = rhs[icol] - u[icol];
        }
        return ret;
    }
    double compute_residual_norm2(const std::vector<double>& residual) const {
        double norm2 = 0.0;
        double full_vol = 0.0;
        for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
            double vol = grid_->cell_volume(icell);
            double r = residual[icell] / vol;
            norm2 += vol * pow2(r);
            full_vol += vol;
        }
        return std::sqrt(norm2 / full_vol);
    }
};

class GaussData : public ITestData {
    static constexpr double SIGMA = 0.1;
public:
    double init_solution(Point p) const override {
        return std::exp(-pow2(p.x / SIGMA));
    };
    Vector velocity(Point) const override {
        return {1, 0, 0};
    }
};
}

class RotationData : public ITestData {
    static constexpr double R0 = 0.15;
    const Point center_{0.5, 0.5};
    const Point cone_center_{0.5, 0.25};
    const Point cylinder_center_{0.5, 0.75};
public:
    Point cone_center(double t) const {
        return rotate(cone_center_, std::numbers::pi * t, center_);
    }
    Vector velocity(Point p) const override {
        return {-std::numbers::pi * (p.y - center_.y), std::numbers::pi * (p.x - center_.x), 0};
    }
    double init_solution(Point p) const override {
        double r = vector_abs(p - cone_center_) / R0;
        if (r < 1.0) {
            return 1.0 - r;
        }
        r = vector_abs(p - cylinder_center_) / R0;
        if (r < 1.0) {
            if (std::abs(p.x - cylinder_center_.x) >= 0.025 || p.y >= 0.85) {
                return 1.0;
            }
        }
        return 0.0;
    }
    double exact_solution(Point p, double t) const override {
        Point p0 = rotate(p, -std::numbers::pi * t, center_);
        return init_solution(p0);
    }
};

TEST_CASE("Transport 1D FVM solver", "[transport1-fvm-explicit]") {
    std::cout << std::endl << "--- cfd_test [transport1-fvm-explicit] --- " << std::endl;
    const double tend = 0.4;
    const double save_dt = 0.05;
    const size_t n_cells = 50;
    auto compute = [&](BaseProblem& worker, const std::string& out_file) {
        std::unique_ptr<VtkUtils::TimeSeriesWriter> writer;
        if (!out_file.empty()) {
            writer = std::make_unique<VtkUtils::TimeSeriesWriter>(out_file);
            writer->set_time_step(save_dt);
            worker.save_vtk(writer->add(0.0));
        }
        while (worker.current_time() < tend - 1e-9) {
            worker.step();
            if (writer) {
                if (auto fn = writer->add(worker.current_time()); !fn.empty()) {
                    worker.save_vtk(fn);
                }
            }
        }
    };
    auto data = std::make_shared<GaussData>();
    {
        const double dt = 2e-3;
        auto grid = std::make_shared<Grid1D>(0, 1, n_cells);
        ExplicitSolver<Limiter::UPWIND> worker(grid, dt, data);
        compute(worker, "transport1_upwind");
        double norm2 = worker.compute_norm2();
        std::cout << "Upwind norm2 = " << norm2 << std::endl;
        CHECK(norm2 == Approx(0.1122613364).margin(1e-6));
    }
    {
        const double dt = 2e-3;
        auto grid = std::make_shared<Grid1D>(0, 1, n_cells);
        ExplicitSolver<Limiter::MINMOD> worker(grid, dt, data);
        compute(worker, "transport1");
        double norm2 = worker.compute_norm2();
        std::cout << "norm2 = " << norm2 << std::endl;
        CHECK(norm2 == Approx(0.0339889995).margin(1e-6));
    }
}

TEST_CASE("Transport 1D FVM theta solver", "[transport1-fvm-theta]") {
    std::cout << std::endl << "--- cfd_test [transport1-fvm-theta] --- " << std::endl;
    const double tend = 0.4;
    const double dt = 2e-3;
    const double save_dt = 0.05;
    const size_t n_cells = 50;
    auto compute = [&](BaseProblem& worker, const std::string& out_file) {
        std::unique_ptr<VtkUtils::TimeSeriesWriter> writer;
        if (!out_file.empty()) {
            writer = std::make_unique<VtkUtils::TimeSeriesWriter>(out_file);
            writer->set_time_step(save_dt);
            worker.save_vtk(writer->add(0.0));
        }
        while (worker.current_time() < tend - 1e-9) {
            worker.step();
            if (writer) {
                if (auto fn = writer->add(worker.current_time()); !fn.empty()) {
                    worker.save_vtk(fn);
                }
            }
        }
    };
    auto data = std::make_shared<GaussData>();
    auto grid = std::make_shared<Grid1D>(0, 1, n_cells);
    {
        const double theta = 0.0;
        ThetaScheme_UpwindPreconditioner<Limiter::MINMOD> worker(grid, dt, theta, data);
        compute(worker, "transport1_theta_explicit_minmod");
        double norm1 = worker.compute_norm1();
        double norm2 = worker.compute_norm2();
        std::cout << "Explicit/Minmod, theta = " << theta << ", norm1 = " << norm1 << ", norm2 = " << norm2
                  << std::endl;
        CHECK(norm1 == Approx(0.0162563).margin(1e-6));
        CHECK(norm2 == Approx(0.0339889995).margin(1e-6));
    }
    {
        const double theta = 1.0;
        ThetaScheme_UpwindPreconditioner<Limiter::UPWIND> worker(grid, dt, theta, data);
        compute(worker, "transport1_implicit_upwind");
        double norm1 = worker.compute_norm1();
        double norm2 = worker.compute_norm2();
        std::cout << "Implicit/Upwind, theta = " << theta << ", norm1 = " << norm1 << ", norm2 = " << norm2
                  << std::endl;
        CHECK(norm1 == Approx(0.0785572).margin(1e-6));
        CHECK(norm2 == Approx(0.1262855614).margin(1e-6));
    }
    {
        const double theta = 0.5;
        ThetaScheme_UpwindPreconditioner<Limiter::MINMOD> worker(grid, dt, theta, data);
        compute(worker, "transport1_cn_minmod");
        double norm1 = worker.compute_norm1();
        double norm2 = worker.compute_norm2();
        std::cout << "Crank-Nicolson/Minmod, theta = " << theta << ", norm1 = " << norm1 << ", norm2 = " << norm2
                  << std::endl;
        CHECK(norm1 == Approx(0.0221053).margin(1e-6));
        CHECK(norm2 == Approx(0.0426223712).margin(1e-6));
    }
    auto check_profile = [&](BaseProblem& worker, const std::string& name, const std::string& out_file, double ref1,
                             double ref2) {
        compute(worker, out_file);
        const double norm1 = worker.compute_norm1();
        const double norm2 = worker.compute_norm2();
        std::cout << name << ", norm1 = " << norm1 << ", norm2 = " << norm2 << std::endl;
        CHECK(norm1 == Approx(ref1).margin(1e-6));
        CHECK(norm2 == Approx(ref2).margin(1e-6));
    };
    {
        ThetaScheme_UpwindPreconditioner<Limiter::UPWIND> worker(grid, dt, 0.0, data);
        check_profile(worker, "Explicit/Upwind, theta = 0", "transport1_theta_explicit_upwind", 0.0695631295,
                      0.1122613364);
    }
    {
        ThetaScheme_UpwindPreconditioner<Limiter::UPWIND> worker(grid, dt, 0.5, data);
        check_profile(worker, "Crank-Nicolson/Upwind, theta = 0.5", "transport1_cn_upwind", 0.0741578758, 0.1195297978);
    }
    {
        ExplicitSolver<Limiter::SUPERBEE> worker(grid, dt, data);
        check_profile(worker, "Explicit/Superbee", "transport1_explicit_superbee", 0.0228420074, 0.0421717367);
    }
    {
        ThetaScheme_UpwindPreconditioner<Limiter::CENTRAL> worker(grid, dt, 0.5, data);
        check_profile(worker, "Crank-Nicolson/Central, theta = 0.5", "transport1_cn_central", 0.0186577106,
                      0.0340459906);
    }
}

TEST_CASE("Transport 1D FVM convergence", "[transport1-fvm-convergence]") {
    std::cout << std::endl << "--- cfd_test [transport1-fvm-convergence] --- " << std::endl;
    const double tend = 0.4;
    const double dt = 1e-4;
    const std::vector<size_t> n_cells_list = {10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000};
    auto data = std::make_shared<GaussData>();
    std::ofstream fout("transport1_fvm_convergence.csv");
    REQUIRE(fout.is_open());
    fout << std::setprecision(15);
    fout << "scheme,N,h,Co,norm1,norm2" << std::endl;
    auto compute = [&](BaseProblem& worker, const std::string& name, size_t n_cells) {
        while (worker.current_time() < tend - 1e-9) {
            worker.step();
        }
        double norm1 = worker.compute_norm1();
        double norm2 = worker.compute_norm2();
        double h = 1.0 / static_cast<double>(n_cells);
        double co = dt / h;
        fout << name << "," << n_cells << "," << h << "," << co << "," << norm1 << "," << norm2 << std::endl;
        std::cout << name << ", N = " << n_cells << ", norm1 = " << norm1 << ", norm2 = " << norm2 << std::endl;
        CHECK(std::isfinite(norm1));
        CHECK(std::isfinite(norm2));
        CHECK(norm1 >= 0.0);
        CHECK(norm1 <= norm2);
    };
    for (size_t n_cells: n_cells_list) {
        auto grid = std::make_shared<Grid1D>(0, 1, n_cells);
        {
            ExplicitSolver<Limiter::UPWIND> worker(grid, dt, data);
            compute(worker, "Explicit/Upwind", n_cells);
        }
        {
            ExplicitSolver<Limiter::MINMOD> worker(grid, dt, data);
            compute(worker, "Explicit/Minmod", n_cells);
        }
        {
            ExplicitSolver<Limiter::SUPERBEE> worker(grid, dt, data);
            compute(worker, "Explicit/Superbee", n_cells);
        }
        {
            const double theta = 0.5;
            ThetaScheme_UpwindPreconditioner<Limiter::CENTRAL> worker(grid, dt, theta, data);
            compute(worker, "Crank-Nicolson/Central", n_cells);
        }
        {
            const double theta = 0.5;
            ThetaScheme_UpwindPreconditioner<Limiter::MINMOD> worker(grid, dt, theta, data);
            compute(worker, "Crank-Nicolson/Minmod", n_cells);
        }
    }
}

TEST_CASE("Transport 2D FVM solver", "[transport2-fvm]") {
    std::cout << std::endl << "--- cfd_test [transport2-fvm] --- " << std::endl;
    const size_t n_cells = 80;
    const double dt = 1e-3;
    const double tend = 2.0;
    const double save_dt = 0.05;
    const double r_eps = 0.1;
    const double theta = 0.5;
    auto grid = std::make_shared<RegularGrid2D>(0, 1, 0, 1, n_cells, n_cells);
    auto data = std::make_shared<RotationData>();
    std::ofstream fout("transport2_fvm.csv");
    REQUIRE(fout.is_open());
    fout << std::setprecision(15);
    fout << "scheme,t,norm1,norm2,e_max" << std::endl;
    auto compute = [&](BaseProblem& worker, const std::string& name, const std::string& out_file) {
        std::cout << std::endl << name << std::endl;
        VtkUtils::TimeSeriesWriter writer(out_file);
        writer.set_time_step(save_dt);
        CHECK(worker.compute_norm1() == Approx(0.0).margin(1e-12));
        CHECK(worker.compute_norm2() == Approx(0.0).margin(1e-12));
        auto save = [&]() {
            double t = worker.current_time();
            if (auto fn = writer.add(t); !fn.empty()) {
                worker.save_vtk(fn);
                double norm1 = worker.compute_norm1();
                double norm2 = worker.compute_norm2();
                Point center = data->cone_center(t);
                double u_max = worker.compute_local_max(center, r_eps);
                double e_max = 1.0 - u_max;
                fout << name << "," << t << "," << norm1 << "," << norm2 << "," << e_max << std::endl;
                std::cout << "t = " << t << ", norm1 = " << norm1 << ", norm2 = " << norm2 << ", e_max = " << e_max
                          << std::endl;
                CHECK(std::isfinite(norm1));
                CHECK(std::isfinite(norm2));
                CHECK(std::isfinite(e_max));
            }
        };
        save();
        while (worker.current_time() < tend - 1e-9) {
            worker.step();
            save();
        }
    };
    {
        ExplicitSolver<Limiter::UPWIND> worker(grid, dt, data);
        compute(worker, "Explicit/Upwind", "transport2_explicit_upwind");
    }
    {
        ExplicitSolver<Limiter::MINMOD> worker(grid, dt, data);
        compute(worker, "Explicit/Minmod", "transport2_explicit_minmod");
    }
    {
        ExplicitSolver<Limiter::SUPERBEE> worker(grid, dt, data);
        compute(worker, "Explicit/Superbee", "transport2_explicit_superbee");
    }
    {
        ThetaScheme_UpwindPreconditioner<Limiter::CENTRAL> worker(grid, dt, theta, data);
        compute(worker, "Crank-Nicolson/Central", "transport2_cn_central");
    }
    {
        ThetaScheme_UpwindPreconditioner<Limiter::MINMOD> worker(grid, dt, theta, data);
        compute(worker, "Crank-Nicolson/Minmod", "transport2_crank_nicolson_minmod");
    }
}