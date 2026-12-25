#include "cfd/fvm/fvm_extended_collocations.hpp"
#include "cfd/fvm/fvm_gradient.hpp"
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
#include "utils/filesystem.hpp"
#include "utils/tvd_limiter.hpp"
#include <algorithm>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <utility>

#include <limits>
#include <stdexcept>

#include <cmath>

#include <iomanip>

using namespace cfd;

namespace {

class BaseTestData {
public:
    virtual ~BaseTestData() = default;

    BaseTestData(double m) : m_(m) {}

    virtual double flux(double s) const {
        s = std::clamp(s, 0.0, 1.0);
        double s2 = pow2(s);
        return s2 / (s2 + m_ * pow2(1.0 - s));
    }

    virtual double dflux_ds(double s) const {
        s = std::clamp(s, 0.0, 1.0);
        double denom = pow2(s) + m_ * pow2(1.0 - s);
        return (2.0 * m_ * s * (1.0 - s)) / pow2(denom);
    }

    virtual double init_solution(Point p) const {
        return exact_solution(p, 0);
    }
    virtual Vector velocity(Point p) const = 0;
    virtual double exact_solution(Point p, double t) const = 0;
    virtual std::optional<double> boundary_value(Point p) const = 0;

    virtual double max_dflux_ds(double s0, double s1) const {
        if (s_inf_ < 0) {
            s_inf_ = golden_section_max_solver([&](double s) { return std::abs(dflux_ds(s)); }, 0.0, 1.0);
        }

        double lo = std::min(s0, s1);
        double hi = std::max(s0, s1);
        double res = std::max(std::abs(dflux_ds(lo)), std::abs(dflux_ds(hi)));
        if (s_inf_ > lo && s_inf_ < hi) {
            res = std::max(res, std::abs(dflux_ds(s_inf_)));
        }
        return res;
    }

protected:
    const double m_; // = mu_w / mu_o

    mutable double s_inf_ = -1;
};

////////////////////////////////////////////////////////////////////////////////
// 1D linear solution
////////////////////////////////////////////////////////////////////////////////
class TestData1D : public BaseTestData {
public:
    explicit TestData1D(double m = 0.5)
        : BaseTestData(m),
          s_shock_(std::sqrt(m / (1.0 + m))),
          v_shock_(dflux_ds(s_shock_)) {}

    Vector velocity(Point) const override {
        return {1, 0, 0};
    }

    double exact_solution(Point p, double t) const override {
        double x = p.x;
        if (x <= 0.0) {
            return 1.0;
        }
        double xi = x / t;
        if (xi > v_shock_) {
            return 0.0;
        }
        // F'(s) = xi, s in [s_shock, 1.0]
        return bisection_solver([&](double s) { return dflux_ds(s) - xi; }, s_shock_, 1.0);
    }

    std::optional<double> boundary_value(Point p) const override {
        return (p.x < 1e-8) ? std::optional<double>(1.0) : std::nullopt;
    };

    // T3. Параметры скачка насыщенности
    // Величина скачка насыщенности s*
    double s_shock() const {
        return s_shock_;
    }

    double v_shock() const {
        return v_shock_;
    }

protected:
    const double s_shock_;
    const double v_shock_;
};

////////////////////////////////////////////////////////////////////////////////
// Gravity
////////////////////////////////////////////////////////////////////////////////
class GravitySegregationData : public BaseTestData {
public:
    GravitySegregationData(double m = 1.0, double g_num = 1.0, Vector g_dir = {-1.0, 0.0, 0.0})
        : BaseTestData(m),
          g_num_(g_num),
          g_dir_(g_dir / vector_abs(g_dir)) {

        // f'(s_max) = 0
        double sqrt_m = std::sqrt(m_);
        double s_max = sqrt_m / (1.0 + sqrt_m);

        // left shock
        s1_shock_ = bisection_solver([&](double s) { return dflux_ds(s) - flux(s) / s; }, 1e-6, s_max);
        v1_shock_ = dflux_ds(s1_shock_);

        // right shock
        s2_shock_ = bisection_solver([&](double s) { return dflux_ds(s) + flux(s) / (1.0 - s); }, s_max, 1.0 - 1e-6);
        v2_shock_ = -dflux_ds(s2_shock_);
    }

    double flux(double s) const override {
        s = std::clamp(s, 0.0, 1.0);
        double s2 = pow2(s);
        double om_s2 = pow2(1.0 - s);
        return (s2 * om_s2) / (s2 + m_ * om_s2);
    }

    double dflux_ds(double s) const override {
        s = std::clamp(s, 0.0, 1.0);
        double om_s = 1.0 - s;
        double num = pow2(s) * pow2(om_s);
        double den = pow2(s) + m_ * pow2(om_s);
        double dnum = 2.0 * s * om_s * (1.0 - 2.0 * s);
        double dden = 2.0 * s - 2.0 * m_ * om_s;
        return (dnum * den - num * dden) / pow2(den);
    }

    Vector velocity(Point) const override {
        return g_num_ * g_dir_;
    }

    double exact_solution(Point p, double t) const override {
        double h = p.x - 0.5;
        if (t <= 1e-14) {
            return (h < 0.0) ? 0.0 : 1.0;
        }
        double xi = h / (g_num_ * t);
        if (xi <= -v1_shock_) {
            return 0.0;
        }
        if (xi >= v2_shock_) {
            return 1.0;
        }
        return bisection_solver([&](double s) { return -dflux_ds(s) - xi; }, s1_shock_, s2_shock_);
    }

    std::optional<double> boundary_value(Point) const override {
        return std::nullopt;
    }

    double max_dflux_ds(double s0, double s1) const override {
        if (s_inf1_ < 0) {
            double s_max = std::sqrt(m_) / (1.0 + std::sqrt(m_));
            s_inf1_ = golden_section_max_solver([&](double s) { return std::abs(dflux_ds(s)); }, 0.0, s_max);
            s_inf2_ = golden_section_max_solver([&](double s) { return std::abs(dflux_ds(s)); }, s_max, 1.0);
        }
        double lo = std::min(s0, s1);
        double hi = std::max(s0, s1);
        double ret = std::max(std::abs(dflux_ds(lo)), std::abs(dflux_ds(hi)));
        if (s_inf1_ > lo && s_inf1_ < hi) {
            ret = std::max(ret, std::abs(dflux_ds(s_inf1_)));
        }
        if (s_inf2_ > lo && s_inf2_ < hi) {
            ret = std::max(ret, std::abs(dflux_ds(s_inf2_)));
        }
        return ret;
    }

private:
    const double g_num_;
    const Vector g_dir_;

    double s1_shock_;
    double s2_shock_;
    double v1_shock_;
    double v2_shock_;
    mutable double s_inf1_ = -1;
    mutable double s_inf2_ = -1;
};

////////////////////////////////////////////////////////////////////////////////
// BaseProblem
////////////////////////////////////////////////////////////////////////////////
enum class SaturationBounds { Unchecked, Conservative };

class BaseProblem {
public:
    virtual ~BaseProblem() = default;

    BaseProblem(std::shared_ptr<IGrid> grid, double dt, std::shared_ptr<BaseTestData> test_data,
                SaturationBounds bounds = SaturationBounds::Unchecked)
        : grid_(grid),
          ecol_(*grid_),
          grad_computer_(std::make_shared<GaussLinearFvmCellGradient>(*grid_, ecol_)),
          dt_(dt),
          test_data_(test_data),
          s_(ecol_.size(), 0.0),
          un_(grid_->n_faces(), 0.0),
          bounds_(bounds) {

        for (size_t icolloc = 0; icolloc < ecol_.size(); ++icolloc) {
            s_[icolloc] = test_data_->init_solution(ecol_.points[icolloc]);
        }

        for (size_t iface = 0; iface < grid_->n_faces(); ++iface) {
            Point p = grid_->face_center(iface);
            Vector n_ij = grid_->face_normal(iface);
            un_[iface] = dot_product(test_data_->velocity(p), n_ij);
        }

        update_bc();
        if (bounds_ == SaturationBounds::Conservative) {
            check_upwind_cfl();
            check_saturation();
        }
    }

    void step() {
        time_ += dt_;
        // fluxes
        std::vector<double> fluxes = compute_face_fluxes(s_);
        if (bounds_ == SaturationBounds::Conservative) {
            limit_face_corrections(fluxes);
        }

        if (bounds_ == SaturationBounds::Conservative) {
            // Суммируем переносы в единицах массы до деления на объём.
            // Это уменьшает погрешность в ячейках с насыщенностью около 1.
            std::vector<double> mass_change(grid_->n_cells(), 0.0);
            for (size_t face = 0; face < grid_->n_faces(); ++face) {
                const auto [left, right] = grid_->tab_face_cell(face);
                const double transfer = dt_ * grid_->face_area(face) * fluxes[face];
                if (left != INVALID_INDEX) {
                    mass_change[left] -= transfer;
                }
                if (right != INVALID_INDEX) {
                    mass_change[right] += transfer;
                }
            }
            for (size_t cell = 0; cell < grid_->n_cells(); ++cell) {
                s_[cell] += mass_change[cell] / grid_->cell_volume(cell);
            }
            check_saturation();
        } else {
            // Исходное обновление для остальных заданий.
            for (size_t iface = 0; iface < grid_->n_faces(); ++iface) {
                auto [cell_left, cell_right] = grid_->tab_face_cell(iface);
                double f = fluxes[iface] * grid_->face_area(iface);
                if (cell_left != INVALID_INDEX) {
                    s_[cell_left] -= dt_ / grid_->cell_volume(cell_left) * f;
                }
                if (cell_right != INVALID_INDEX) {
                    s_[cell_right] += dt_ / grid_->cell_volume(cell_right) * f;
                }
            }
        }
        update_bc();
    }

    std::pair<double, double> saturation_range() const {
        const auto [lo, hi] = std::minmax_element(s_.begin(), s_.begin() + grid_->n_cells());
        return {*lo, *hi};
    }

    void save_vtk(const std::string& filename) const {
        grid_->save_vtk(filename);
        VtkUtils::add_cell_data(s_, "numerical", filename, grid_->n_cells());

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
            double diff = s_[icell] - test_data_->exact_solution(grid_->cell_center(icell), time_);
            double vol = grid_->cell_volume(icell);
            norm2 += vol * pow2(diff);
            full_vol += vol;
        }
        return std::sqrt(norm2 / full_vol);
    }

protected:
    std::shared_ptr<IGrid> grid_;
    const FvmExtendedCollocations ecol_;
    const std::shared_ptr<IFvmCellGradient> grad_computer_;
    const double dt_;
    const std::shared_ptr<BaseTestData> test_data_;
    std::vector<double> s_;
    std::vector<double> un_;
    double time_ = 0.0;

    void update_bc() {
        for (size_t iface: grid_->boundary_faces()) {
            auto val = test_data_->boundary_value(grid_->face_center(iface));
            size_t icol = ecol_.boundary_colloc(iface);
            if (val.has_value()) {
                s_[icol] = val.value();
            } else {
                s_[icol] = s_[ecol_.near_boundary_colloc(iface)];
            }
        }
    }

    virtual std::vector<double> compute_face_fluxes(const std::vector<double>& s) const = 0;

private:
    const SaturationBounds bounds_;
    static constexpr double bound_tol_ = 1e-10;

    void check_upwind_cfl() const {
        // Для монотонного потока и дивергентно-свободной скорости:
        // dt * max(f') * sum(outgoing face rates) / volume <= 1.
        std::vector<double> outflow(grid_->n_cells(), 0.0);
        for (size_t face = 0; face < grid_->n_faces(); ++face) {
            const auto [left, right] = grid_->tab_face_cell(face);
            const size_t donor = un_[face] >= 0.0 ? left : right;
            if (donor != INVALID_INDEX) {
                outflow[donor] += std::abs(un_[face]) * grid_->face_area(face);
            }
        }
        const double max_slope = test_data_->max_dflux_ds(0.0, 1.0);
        for (size_t cell = 0; cell < grid_->n_cells(); ++cell) {
            const double c = dt_ * max_slope * outflow[cell] / grid_->cell_volume(cell);
            if (!(c <= 1.0)) {
                throw std::runtime_error("T5: UPWIND CFL > 1; reduce dt");
            }
        }
    }

    static bool is_bounded(double s) {
        return s >= -bound_tol_ && s <= 1.0 + bound_tol_;
    }

    void check_saturation() const {
        for (size_t cell = 0; cell < grid_->n_cells(); ++cell) {
            if (!is_bounded(s_[cell])) {
                throw std::runtime_error("T5: saturation outside [0,1] in cell " +
                                         std::to_string(cell) + ", t=" + std::to_string(time_));
            }
        }
    }

    void limit_face_corrections(std::vector<double>& fluxes) const {
        const size_t n = grid_->n_cells();
        const size_t faces = grid_->n_faces();
        // Низкопорядковая масса и суммарные запрошенные поправки по знакам.
        std::vector<double> mass(n), incoming(n, 0.0), outgoing(n, 0.0);
        std::vector<double> low_flux(faces), correction(faces, 0.0);
        for (size_t cell = 0; cell < n; ++cell) {
            mass[cell] = s_[cell] * grid_->cell_volume(cell);
        }

        for (size_t face = 0; face < faces; ++face) {
            const auto [left, right] = grid_->tab_face_cell(face);
            const auto [left_colloc, right_colloc] = ecol_.tab_face_colloc(face);
            const size_t upwind = un_[face] >= 0.0 ? left_colloc : right_colloc;
            low_flux[face] = un_[face] * test_data_->flux(s_[upwind]);
            const double scale = dt_ * grid_->face_area(face);
            const double transfer = scale * low_flux[face];
            if (left != INVALID_INDEX) {
                mass[left] -= transfer;
            }
            if (right != INVALID_INDEX) {
                mass[right] += transfer;
            }
            // На физической границе сохраняем базовый поток.
            if (left == INVALID_INDEX || right == INVALID_INDEX) {
                continue;
            }

            const double extra = scale * (fluxes[face] - low_flux[face]);
            correction[face] = extra;
            if (extra >= 0.0) {
                outgoing[left] += extra;
                incoming[right] += extra;
            } else {
                incoming[left] -= extra;
                outgoing[right] -= extra;
            }
        }

        // Разрешённые доли запрошенного притока/оттока, а не обрезка решения.
        for (size_t cell = 0; cell < n; ++cell) {
            const double volume = grid_->cell_volume(cell);
            if (!is_bounded(mass[cell] / volume)) {
                throw std::runtime_error("T5: UPWIND update outside [0,1]; check CFL and boundary data");
            }
            // Несколько единиц машинной точности для арифметики по граням.
            const double roundoff = 16.0 * std::numeric_limits<double>::epsilon() * volume;
            incoming[cell] = incoming[cell] > 0.0
                ? std::clamp((volume - mass[cell] - roundoff) / incoming[cell], 0.0, 1.0) : 1.0;
            outgoing[cell] = outgoing[cell] > 0.0
                ? std::clamp((mass[cell] - roundoff) / outgoing[cell], 0.0, 1.0) : 1.0;
        }

        for (size_t face = 0; face < faces; ++face) {
            const auto [left, right] = grid_->tab_face_cell(face);
            if (left == INVALID_INDEX || right == INVALID_INDEX) {
                fluxes[face] = low_flux[face];
                continue;
            }
            // Один и тот же множитель для обеих ячеек: сколько одна теряет,
            // столько же другая получает.
            const double alpha = correction[face] >= 0.0
                ? std::min(outgoing[left], incoming[right])
                : std::min(outgoing[right], incoming[left]);
            fluxes[face] = low_flux[face] + alpha * (fluxes[face] - low_flux[face]);
        }
    }
};

////////////////////////////////////////////////////////////////////////////////
// ExplicitSolver
////////////////////////////////////////////////////////////////////////////////
template<Limiter L>
class ExplicitSolver : public BaseProblem {
public:
    ExplicitSolver(std::shared_ptr<IGrid> grid, double dt, std::shared_ptr<BaseTestData> data,
                   SaturationBounds bounds = SaturationBounds::Unchecked,
                   bool triangular_reconstruction = false)
        : BaseProblem(grid, dt, data, bounds),
          triangular_reconstruction_(triangular_reconstruction) {
        if (triangular_reconstruction_) {
            least_squares_ = std::make_shared<LeastSquaresFvmCellGradient>(*grid_, ecol_);
            neighbours_.resize(grid_->n_cells());
            for (size_t i = 0; i < grid_->n_cells(); ++i)
                neighbours_[i] = ecol_.tab_colloc_colloc(i);
            face_centers_.reserve(grid_->n_faces());
            for (size_t face = 0; face < grid_->n_faces(); ++face)
                face_centers_.push_back(grid_->face_center(face));
        }
    }

private:
    const bool triangular_reconstruction_;
    std::shared_ptr<IFvmCellGradient> least_squares_;
    std::vector<std::vector<size_t>> neighbours_;
    std::vector<Point> face_centers_;

    std::vector<double> compute_face_fluxes(const std::vector<double>& s) const override {
        std::vector<Vector> grad;
        if constexpr (L != Limiter::UPWIND)
            grad = triangular_reconstruction_ ? least_squares_->compute(s) : grad_computer_->compute(s);
        std::vector<double> lower, upper;
        if (triangular_reconstruction_ && L != Limiter::UPWIND) {
            lower.resize(grid_->n_cells());
            upper.resize(grid_->n_cells());
            for (size_t i = 0; i < grid_->n_cells(); ++i) {
                lower[i] = upper[i] = s[i];
                for (size_t j : neighbours_[i]) {
                    lower[i] = std::min(lower[i], s[j]);
                    upper[i] = std::max(upper[i], s[j]);
                }
            }
        }

        std::vector<double> fluxes(grid_->n_faces(), 0.0);
        for (size_t iface = 0; iface < grid_->n_faces(); ++iface) {
            auto [left, right] = ecol_.tab_face_colloc(iface);
            double un = un_[iface];
            if (un < 0) {
                std::swap(left, right);
            }

            if constexpr (L == Limiter::UPWIND) {
                fluxes[iface] = un * test_data_->flux(s[left]);
                continue;
            }
            double r = 0;
            bool internal = ecol_.is_internal_colloc(left) && ecol_.is_internal_colloc(right);
            if (internal) {
                Vector ci = ecol_.points[left];
                Vector cj = ecol_.points[right];
                double s_prev = s[right] - 2 * dot_product(cj - ci, grad[left]);
                r = compute_slope_ratio(s_prev, s[left], s[right]);
            }
            double phi = limiter<L>(r);
            if (triangular_reconstruction_ && internal) {
                // Reconstruct saturation at the actual face centre and limit
                // it by the neighbouring cell values. The flux remains shared.
                Vector displacement = face_centers_[iface] - ecol_.points[left];
                double s_face = s[left] + std::min(1.0, phi) * dot_product(displacement, grad[left]);
                s_face = std::clamp(s_face, lower[left], upper[left]);
                fluxes[iface] = un * test_data_->flux(s_face);
            } else {
                double f_i = test_data_->flux(s[left]);
                double f_j = test_data_->flux(s[right]);
                fluxes[iface] = un * (f_i + 0.5 * phi * (f_j - f_i));
            }
        }
        return fluxes;
    }
};
// Task2. Courant Number upwind & minmod
template<Limiter L>
class CourantSolver : public ExplicitSolver<L> {
public:
    using ExplicitSolver<L>::ExplicitSolver;

    double compute_courant_approx() const;
    double compute_courant_exact() const;
};
// T2. Приближённое число Куранта
template<Limiter L>
double CourantSolver<L>::compute_courant_approx() const {

    const size_t n_cells = this->grid_->n_cells();

    double courant_max = 0.0;

    for (size_t icell = 0; icell < n_cells; ++icell) {

        // s - водонасыщенность (в ячейке)
        double s = this->s_[icell];

        // T4. Определение линейного размера ячейки
        // § 2.7.5, стр. 83, формула (2.85)
        double vol = this->grid_->cell_volume(icell);
        double h;

        if (this->grid_->dim() == 1) {
            h = vol;
        } else {
            h = std::sqrt(vol);
        }

        // точка центра ячейки
        Point p = this->grid_->cell_center(icell);
        // скорость
        Vector u = this->test_data_->velocity(p);

        // скорость нелинейного переноса
        double a = u.x * this->test_data_->dflux_ds(s);

        // локальное число Куранта
        double ci = this->dt_ * std::abs(a) / h;

        courant_max = std::max(courant_max, ci);
    }

    return courant_max;
}

////////////////////////////////////////////////////////////////////////////////
// T2. Точное число Куранта
////////////////////////////////////////////////////////////////////////////////
template<Limiter L>
double CourantSolver<L>::compute_courant_exact() const {

    const size_t n_cells = this->grid_->n_cells();
    const size_t n_faces = this->grid_->n_faces();

    // выходящий расход для каждой ячейки
    std::vector<double> outflow(n_cells, 0.0);

    // 1. Вычисление выходящих расходов по граням
    for (size_t iface = 0; iface < n_faces; ++iface) {

        auto [cell_left, cell_right] = this->grid_->tab_face_cell(iface);

        double un = this->un_[iface];

        // площадь грани
        double area = this->grid_->face_area(iface);

        // выходящий расход из левой ячейки
        if (cell_left != INVALID_INDEX) {
            outflow[cell_left] += std::max(un, 0.0) * area;
        }

        // для правой ячейки
        if (cell_right != INVALID_INDEX) {
            outflow[cell_right] += std::max(-un, 0.0) * area;
        }
    }

    // 2. Вычисление диагональных элементов матрицы переноса
    //    и глобального числа Куранта
    double courant_max = 0.0;
    for (size_t icell = 0; icell < n_cells; ++icell) {

        double s = this->s_[icell];
        double vol = this->grid_->cell_volume(icell);

        // Вычисление отношения f(s_i)/s_i
        // При s = 0 используем предел f(s)/s -> 0
        double ratio = 0.0;

        if (s > 0.0) {
            ratio = this->test_data_->flux(s) / s;
        }
        // диагональный элемент матрицы переноса
        double lii = -outflow[icell] * ratio;

        // локальное число Куранта
        double ci = this->dt_ * std::abs(lii) / vol;

        courant_max = std::max(courant_max, ci);
    }

    return courant_max;
}
////////////////////////////////////////////////////////////////////////////////
// T3. Исследование сеточной сходимости
////////////////////////////////////////////////////////////////////////////////

template<Limiter L>
class ConvergenceSolver : public CourantSolver<L> {
public:
    // Наследование конструктора
    using CourantSolver<L>::CourantSolver;

    // Среднее абсолютное отклонение L1
    double compute_norm1() const;

    // Координаты начала и конца фронта
    std::pair<double, double> compute_front(double s_shock) const;

    // Ошибка положения и ширина размазывания фронта
    std::pair<double, double> compute_front_errors(const TestData1D& data) const;
};

// Среднее абсолютное отклонение L1
template<Limiter L>
double ConvergenceSolver<L>::compute_norm1() const {

    const size_t n_cells = this->grid_->n_cells();

    double norm1 = 0.0;
    double full_vol = 0.0;

    // Обход всех физических ячеек сетки
    for (size_t icell = 0; icell < n_cells; ++icell) {

        // Отклонение численного решения от точного
        double diff = this->s_[icell] - this->test_data_->exact_solution(this->grid_->cell_center(icell), this->time_);

        // Объём ячейки
        double vol = this->grid_->cell_volume(icell);

        // Суммирование абсолютных отклонений с учётом объёма
        norm1 += vol * std::abs(diff);

        // Полный объём расчётной области
        full_vol += vol;
    }

    return norm1 / full_vol;
}

// T3. Определение начала и конца фронта водонасыщенности
template<Limiter L>
std::pair<double, double> ConvergenceSolver<L>::compute_front(double s_shock) const {

    const size_t n_cells = this->grid_->n_cells();

    // Пороговые значения водонасыщенности
    const double s0 = 0.9 * s_shock;
    const double s1 = 0.05 * s_shock;

    // Начальные значения координат границ фронта
    double x0 = std::numeric_limits<double>::max();
    double x1 = std::numeric_limits<double>::max();

    // Обход всех физических ячеек сетки
    for (size_t icell = 0; icell < n_cells; ++icell) {

        // Водонасыщенность в ячейке
        double s = this->s_[icell];

        // Координата центра ячейки
        double x = this->grid_->cell_center(icell).x;

        // Начало фронта: s_i < 0.9*s*
        if (s < s0) {
            x0 = std::min(x0, x);
        }

        // Конец фронта: s_i < 0.05*s*
        if (s < s1) {
            x1 = std::min(x1, x);
        }
    }

    // Проверка наличия обеих границ фронта
    if (x0 >= std::numeric_limits<double>::max() || x1 >= std::numeric_limits<double>::max()) {
        throw std::runtime_error("Front boundaries not found");
    }

    return {x0, x1};
}

// T3. Ошибка положения и ширина размазывания фронта
template<Limiter L>
std::pair<double, double> ConvergenceSolver<L>::compute_front_errors(const TestData1D& data) const {

    // Координаты начала и конца фронта
    auto [x0, x1] = compute_front(data.s_shock());

    // Численное положение фронта
    double xf = (x0 + x1) / 2.0;

    // Точное положение фронта
    double xf_exact = data.v_shock() * this->time_;

    // Ошибка определения положения фронта
    double ef = std::abs(xf_exact - xf);

    // Ширина размазывания фронта
    double e_delta = x1 - x0;

    return {ef, e_delta};
}

} // namespace

TEST_CASE("Buckley-Leverett 1D FVM solver", "[bucklev1-fvm-linear]") {
    std::cout << std::endl << "--- cfd_test [bucklev1-fvm-linear] --- " << std::endl;
    const double tend = 0.4;
    const double save_dt = 0.05;
    const size_t n_cells = 50;
    const double m = 0.5; // mu_w / mu_o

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

    auto data = std::make_shared<TestData1D>(m);
    {
        const double dt = 2e-3;
        auto grid = std::make_shared<Grid1D>(0, 1, n_cells);
        ExplicitSolver<Limiter::MINMOD> worker(grid, dt, data);
        compute(worker, "bucklev");
        double norm2 = worker.compute_norm2();
        std::cout << "norm2 = " << norm2 << std::endl;
        CHECK(norm2 == Approx(0.033591).margin(1e-6));
    }
    {
        auto grid = std::make_shared<Grid1D>(0, 1, n_cells);
        ExplicitSolver<Limiter::UPWIND> worker(grid, 2e-3, data);
        compute(worker, "bucklev_upwind");
        CHECK(worker.compute_norm2() >= 0.0);
    }
    {
        auto grid = std::make_shared<Grid1D>(0, 1, n_cells);
        ExplicitSolver<Limiter::VANLEER> worker(grid, 2e-3, data);
        compute(worker, "bucklev_vanleer");
        CHECK(worker.compute_norm2() >= 0.0);
    }
}

// Task2. Courant Num
TEST_CASE("Buckley-Leverett Courant number 1D", "[bucklev1-fvm-courant]") {
    std::cout << std::endl << "--- cfd_test [bucklev1-fvm-courant] --- " << std::endl;

    const double tend = 0.4;
    const size_t n_cells = 50;
    const double m = 0.5;
    const double dt = 2e-3;

    auto compute = [&](auto& worker, const std::string& out_file, double limit) {
        std::ofstream file(out_file);
        REQUIRE(file.is_open());

        file << "time,c_exact,c_approx\n";

        double max_exact = 0.0;
        double max_approx = 0.0;

        while (worker.current_time() < tend - 1e-9) {

            double c_exact = worker.compute_courant_exact();
            double c_approx = worker.compute_courant_approx();

            max_exact = std::max(max_exact, c_exact);
            max_approx = std::max(max_approx, c_approx);

            file << worker.current_time() << "," << c_exact << "," << c_approx << "\n";

            worker.step();
        }

        std::cout << "max_exact = " << max_exact << std::endl;
        std::cout << "max_approx = " << max_approx << std::endl;

        // проверка условий устойчивости
        CHECK(max_exact <= limit);
        CHECK(max_approx <= limit);
    };

    auto data = std::make_shared<TestData1D>(m);

    {
        std::cout << "UPWIND" << std::endl;

        auto grid = std::make_shared<Grid1D>(0, 1, n_cells);
        CourantSolver<Limiter::UPWIND> worker(grid, dt, data);

        compute(worker, "courant_upwind.csv", 1.0);
    }

    {
        std::cout << "MINMOD" << std::endl;

        auto grid = std::make_shared<Grid1D>(0, 1, n_cells);
        CourantSolver<Limiter::MINMOD> worker(grid, dt, data);

        compute(worker, "courant_minmod.csv", 0.5);
    }
}

////////////////////////////////////////////////////////////////////////////////
// T3. Проверка метрик L1, L2, ef, e_delta
////////////////////////////////////////////////////////////////////////////////

TEST_CASE("Buckley-Leverett metrics check", "[bucklev1-metrics-check]") {
    std::cout << std::endl << "--- cfd_test [bucklev1-metrics-check] --- " << std::endl;

    // Параметры расчёта
    const double tend = 0.4;
    const size_t n_cells = 50;
    const double m = 0.5;
    const double dt = 2e-3;

    // Создание сетки и задание условий задачи
    auto grid = std::make_shared<Grid1D>(0, 1, n_cells);
    auto data = std::make_shared<TestData1D>(m);

    // Создание решателя с ограничителем MINMOD
    ConvergenceSolver<Limiter::MINMOD> worker(grid, dt, data);

    // Временной цикл
    while (worker.current_time() < tend - 1e-9) {
        worker.step();
    }

    // Вычисление норм отклонения
    double norm1 = worker.compute_norm1();
    double norm2 = worker.compute_norm2();

    // Определение границ фронта
    auto [x0, x1] = worker.compute_front(data->s_shock());

    // Численное и точное положение фронта
    double xf = (x0 + x1) / 2.0;
    double xf_exact = data->v_shock() * worker.current_time();

    // Ошибка положения и ширина размазывания фронта
    auto [ef, e_delta] = worker.compute_front_errors(*data);

    // Вывод результатов
    std::cout << "norm1 = " << norm1 << std::endl;
    std::cout << "norm2 = " << norm2 << std::endl;

    std::cout << "s_shock = " << data->s_shock() << std::endl;
    std::cout << "v_shock = " << data->v_shock() << std::endl;

    std::cout << "x0 = " << x0 << std::endl;
    std::cout << "x1 = " << x1 << std::endl;
    std::cout << "xf = " << xf << std::endl;
    std::cout << "xf_exact = " << xf_exact << std::endl;

    std::cout << "ef = " << ef << std::endl;
    std::cout << "e_delta = " << e_delta << std::endl;

    // Проверка норм отклонения
    CHECK(norm1 >= 0.0);
    CHECK(norm1 <= norm2);
    CHECK(norm2 == Approx(0.033591).margin(1e-6));

    // Проверка координат границ фронта
    CHECK(x0 >= 0.0);
    CHECK(x0 <= x1);
    CHECK(x1 <= 1.0);

    // Проверка метрик фронта
    CHECK(ef >= 0.0);
    CHECK(e_delta >= 0.0);
}

////////////////////////////////////////////////////////////////////////////////
// T3. Исследование сеточной сходимости UPWIND, MINMOD, VANLEER
////////////////////////////////////////////////////////////////////////////////

TEST_CASE("Buckley-Leverett grid convergence", "[bucklev1-fvm-convergence]") {
    std::cout << std::endl << "--- cfd_test [bucklev1-fvm-convergence] --- " << std::endl;

    // Параметры расчёта
    const double tend = 0.4;
    const double m = 0.5;
    const double courant = 0.05;

    // Количество ячеек на самой мелкой сетке
    const size_t n_max = 1000;

    // Задание условий задачи
    auto data = std::make_shared<TestData1D>(m);

    // Размер ячейки на самой мелкой сетке
    const double h_min = 1.0 / n_max;

    // Определение шага по времени из условия c = 0.05
    // Формула (2.84), § 3.10, стр. 107
    const double dt_max = courant * h_min / data->v_shock();

    // Корректировка шага для достижения конечного времени
    const size_t n_steps = static_cast<size_t>(std::ceil(tend / dt_max));
    const double dt = tend / static_cast<double>(n_steps);

    // Вывод параметров расчёта
    std::cout << "h_min = " << h_min << std::endl;
    std::cout << "dt_max = " << dt_max << std::endl;
    std::cout << "n_steps = " << n_steps << std::endl;
    std::cout << "dt = " << dt << std::endl;

    // T3. Сохранение результатов исследования сеточной сходимости
    std::ofstream file("convergence.csv");
    REQUIRE(file.is_open());

    // Точность записи численных значений
    file << std::setprecision(15);

    // Заголовок таблицы
    file << "scheme,N,h,L1,L2,ef,e_delta,c_max\n";
    // T3. Вычисление метрик на заданной сетке
    auto compute = [&](auto& worker, const std::string& scheme, size_t n_cells) {
        // Максимальное число Куранта за время расчёта
        double max_exact = 0.0;

        // Временной цикл
        for (size_t istep = 0; istep < n_steps; ++istep) {

            // Вычисление точного числа Куранта
            double c_exact = worker.compute_courant_exact();
            max_exact = std::max(max_exact, c_exact);

            worker.step();
        }

        // Вычисление норм отклонения
        double norm1 = worker.compute_norm1();
        double norm2 = worker.compute_norm2();

        // Ошибка положения и ширина размазывания фронта
        auto [ef, e_delta] = worker.compute_front_errors(*data);

        // Размер ячейки одномерной равномерной сетки
        const double h = 1.0 / static_cast<double>(n_cells);

        // Запись результатов в CSV
        file << scheme << "," << n_cells << "," << h << "," << norm1 << "," << norm2 << "," << ef << "," << e_delta
             << "," << max_exact << std::endl;

        // Вывод результатов
        std::cout << scheme << " " << n_cells << " " << norm1 << " " << norm2 << " " << ef << " " << e_delta << " "
                  << max_exact << std::endl;

        worker.save_vtk("one_" + std::to_string(n_cells) + "_" + scheme + ".vtk");

        // Проверка результатов
        CHECK(worker.current_time() == Approx(tend).margin(1e-9));
        CHECK(norm1 >= 0.0);
        CHECK(norm1 <= norm2);
        CHECK(ef >= 0.0);
        CHECK(e_delta >= 0.0);
        CHECK(max_exact <= courant + 1e-10);

        // Проверка числа Куранта на самой мелкой сетке
        if (n_cells == n_max) {
            CHECK(max_exact == Approx(courant).margin(1e-4));
        }
    };
    // Заголовок таблицы результатов
    std::cout << "\nscheme N L1 L2 ef e_delta c_max" << std::endl;

    // T3. Цикл по сгущающимся сеткам
    for (size_t n_cells: {10, 20, 40, 80, 160, 320, 640, 1000}) {

        // Создание одномерной равномерной сетки
        auto grid = std::make_shared<Grid1D>(0, 1, n_cells);

        // Противопоточная схема UPWIND
        {
            ConvergenceSolver<Limiter::UPWIND> worker(grid, dt, data);
            compute(worker, "UPWIND", n_cells);
        }

        // Схема с ограничителем MINMOD
        {
            ConvergenceSolver<Limiter::MINMOD> worker(grid, dt, data);
            compute(worker, "MINMOD", n_cells);
        }

        // Схема с ограничителем VANLEER
        {
            ConvergenceSolver<Limiter::VANLEER> worker(grid, dt, data);
            compute(worker, "VANLEER", n_cells);
        }
    }
}

// T4 и T5. Общие процедуры для регулярной и треугольной сеток
namespace {
// T4. Результаты расчёта
struct Results {
    double norm1 = 0.0;
    double norm2 = 0.0;
    double ef = 0.0;
    double e_delta = 0.0;
    double max_exact = 0.0;
    double max_approx = 0.0;
};

// T4. Общая процедура расчёта для 1D и 2D
template<Limiter L>
Results compute(ConvergenceSolver<L>& worker, const TestData1D& data, double tend, double save_dt,
                const std::string& out_file) {
    Results result;

    // Как в пункте 1, пустое имя отключает запись VTK
    std::unique_ptr<VtkUtils::TimeSeriesWriter> writer;
    if (!out_file.empty()) {
        writer = std::make_unique<VtkUtils::TimeSeriesWriter>(out_file);
        writer->set_time_step(save_dt);
        worker.save_vtk(writer->add(0.0));
    }

    // Временной цикл
    while (worker.current_time() < tend - 1e-9) {

        // Глобальные числа Куранта на текущем временном слое
        double c_exact = worker.compute_courant_exact();
        double c_approx = worker.compute_courant_approx();

        // Максимальные числа Куранта за время расчёта
        result.max_exact = std::max(result.max_exact, c_exact);
        result.max_approx = std::max(result.max_approx, c_approx);

        // Переход на следующий временной слой
        worker.step();

        // Сохранение решения через заданный интервал времени
        if (writer) {
            if (auto fn = writer->add(worker.current_time()); !fn.empty()) {
                worker.save_vtk(fn);
            }
        }
    }

    // Вычисление норм отклонения
    result.norm1 = worker.compute_norm1();
    result.norm2 = worker.compute_norm2();

    // Ошибка положения и ширина размазывания фронта
    auto [ef, e_delta] = worker.compute_front_errors(data);

    result.ef = ef;
    result.e_delta = e_delta;

    return result;
}

void write_result(std::ostream& out, const char* scheme, const char* dim, const Results& r) {
    out << scheme << "," << dim << "," << r.norm1 << "," << r.norm2 << "," << r.ef << "," << r.e_delta << ","
        << r.max_exact << "," << r.max_approx << "\n";
}
} // namespace

////////////////////////////////////////////////////////////////////////////////
// T4. Сравнение одномерного и двумерного решений на регулярной сетке
////////////////////////////////////////////////////////////////////////////////

TEST_CASE("Buckley-Leverett 2D regular grid", "[bucklev2-fvm-regular]") {
    std::cout << std::endl << "--- cfd_test [bucklev2-fvm-regular] --- " << std::endl;

    // Параметры расчёта
    const double tend = 0.4;
    const size_t nx = 50;
    const size_t ny = 50;
    const double m = 0.5;
    const double dt = 2e-3;
    const double save_dt = 0.05;

    // Задание условий задачи
    auto data = std::make_shared<TestData1D>(m);

    // Создание одномерной сетки
    auto grid1d = std::make_shared<Grid1D>(0, 1, nx);

    // Создание двумерной регулярной сетки
    auto grid2d = std::make_shared<RegularGrid2D>(0, 1, 0, 1, nx, ny);

    // Проверка количества ячеек
    CHECK(grid1d->n_cells() == nx);
    CHECK(grid2d->n_cells() == nx * ny);

    // Сравнение размеров квадратной и одномерной ячеек
    CHECK(std::sqrt(grid2d->cell_volume(0)) == Approx(grid1d->cell_volume(0)).margin(1e-12));

    // T4. Одна строка на каждую схему и размерность
    std::ofstream file("bucklev2_regular.csv");
    REQUIRE(file.is_open());
    file << std::setprecision(15);
    const char* header = "scheme,dimension,L1,L2,ef,e_delta,c_exact,c_approx";
    file << header << "\n";
    std::cout << header << std::endl;

    // Для каждой схемы сравниваем 1D и 2D при одинаковом разбиении по x
    auto compare = [&]<auto L>(const char* scheme) {
        INFO("Scheme: " << scheme);
        ConvergenceSolver<L> worker1d(grid1d, dt, data);
        ConvergenceSolver<L> worker2d(grid2d, dt, data);

        // Сохраняем обе серии для ParaView только при расчёте MINMOD
        const Results result1d = compute(worker1d, *data, tend, save_dt, "bucklev1_regular_" + std::string(scheme));
        const Results result2d = compute(worker2d, *data, tend, save_dt, "bucklev2_regular_" + std::string(scheme));

        write_result(file, scheme, "1D", result1d);
        write_result(file, scheme, "2D", result2d);
        write_result(std::cout, scheme, "1D", result1d);
        write_result(std::cout, scheme, "2D", result2d);

        // T4. Сравнение результатов одномерного и двумерного расчётов
        // § 3.10, стр. 106, пункт 4

        // Сравнение норм отклонения
        CHECK(result1d.norm1 == Approx(result2d.norm1).margin(1e-10));
        CHECK(result1d.norm2 == Approx(result2d.norm2).margin(1e-10));

        // Сравнение характеристик фронта
        CHECK(result1d.ef == Approx(result2d.ef).margin(1e-10));
        CHECK(result1d.e_delta == Approx(result2d.e_delta).margin(1e-10));

        // Сравнение максимальных чисел Куранта
        CHECK(result1d.max_exact == Approx(result2d.max_exact).margin(1e-10));
        CHECK(result1d.max_approx == Approx(result2d.max_approx).margin(1e-10));
    };

    compare.operator()<Limiter::UPWIND>("UPWIND");
    compare.operator()<Limiter::MINMOD>("MINMOD");
    compare.operator()<Limiter::VANLEER>("VANLEER");

    file.close();
    REQUIRE(file.good());
}

////////////////////////////////////////////////////////////////////////////////
// T5. Треугольная сетка, § 3.10, пункт 5
////////////////////////////////////////////////////////////////////////////////

TEST_CASE("Buckley-Leverett 2D triangular grid", "[bucklev2-fvm-unstructured]") {
    const double tend = 0.4;
    const double dt = 0.002;
    const double save_dt = 0.05;
    auto data = std::make_shared<TestData1D>(0.5);

    // Для первого расчёта используем готовую сетку из test_data
    auto grid = UnstructuredGrid2D::vtk_read_p(test_directory_file("trigrid_500.vtk"), true);
    REQUIRE(grid->n_cells() > 0);
    double area = 0.0;
    for (size_t i = 0; i < grid->n_cells(); ++i) {
        area += grid->cell_volume(i);
    }
    CHECK(area == Approx(1.0).margin(1e-10));
    std::cout << "N = " << grid->n_cells() << ", area = " << area << "\n";

    std::ofstream file("bucklev2_unstructured.csv");
    REQUIRE(file.is_open());
    file << std::setprecision(15) << "scheme,dimension,L1,L2,ef,e_delta,c_exact,c_approx\n";

    // Каждой схеме соответствует своя серия из девяти кадров
    auto run = [&]<Limiter L>(const char* scheme, const char* stem) {
        INFO("Scheme: " << scheme);
        ConvergenceSolver<L> worker(grid, dt, data, SaturationBounds::Conservative, true);
        const Results r = compute(worker, *data, tend, save_dt, stem);
        const auto [s_min, s_max] = worker.saturation_range();
        CHECK(s_min >= -1e-10);
        CHECK(s_max <= 1.0 + 1e-10);
        write_result(file, scheme, "2D", r);
        write_result(std::cout, scheme, "2D", r);
        std::cout << scheme << " saturation range at t=" << worker.current_time()
                  << ": [" << s_min << ", " << s_max << "]\n";

        CHECK(worker.current_time() == Approx(tend).margin(1e-9));
        CHECK(r.norm1 >= 0.0);
        CHECK(r.norm1 <= r.norm2 + 1e-12);
        CHECK(r.ef >= 0.0);
        CHECK(r.e_delta >= 0.0);
        const double limit = L == Limiter::UPWIND ? 1.0 : 0.5;
        CHECK(r.max_exact <= limit);
        CHECK(r.max_approx <= limit);
    };

    run.operator()<Limiter::UPWIND>("UPWIND", "bucklev2_unstructured_upwind");
    run.operator()<Limiter::MINMOD>("MINMOD", "bucklev2_unstructured_minmod");
    run.operator()<Limiter::VANLEER>("VANLEER", "bucklev2_unstructured_vanleer");
    file.close();
    REQUIRE(file.good());
}

////////////////////////////////////////////////////////////////////////////////
// T5. Сеточная сходимость на треугольных сетках
////////////////////////////////////////////////////////////////////////////////

TEST_CASE("Buckley-Leverett triangular grid convergence", "[bucklev2-fvm-convergence]") {
    const double tend = 0.4;
    const double target = 0.05;
    auto data = std::make_shared<TestData1D>(0.5);

    // Числа в именах задают желаемое количество ячеек. В CSV пишем фактическое.
    std::vector<std::shared_ptr<UnstructuredGrid2D>> grids;
    double max_rate = 0.0;
    const char* external_grid_dir = std::getenv("CFD310_GRID_DIR");
    for (size_t n_cells: {100, 400, 1600, 2500, 6400, 25600}) {
        const std::string name = "trigrid_" + std::to_string(n_cells) + ".vtk";
        const std::filesystem::path mesh = (external_grid_dir && *external_grid_dir)
            ? std::filesystem::path(external_grid_dir) / name
            : std::filesystem::path(test_directory_file("bucklev/" + name));
        INFO("T5 grid: " << mesh << ". If the grid is missing, set CFD310_GRID_DIR to the directory containing the trigrid_*.vtk files.");
        REQUIRE(std::filesystem::is_regular_file(mesh));
        auto grid = UnstructuredGrid2D::vtk_read_p(mesh.string(), true);
        REQUIRE(grid->n_cells() > 0);
        grids.push_back(grid);

        // При u = (1, 0) сумма исходящих расходов через грани треугольника
        // равна длине его проекции на ось y. См. формулу для l_ii, § 3.10.
        for (size_t i = 0; i < grid->n_cells(); ++i) {
            double ymin = std::numeric_limits<double>::max();
            double ymax = std::numeric_limits<double>::lowest();
            for (size_t j: grid->tab_cell_point(i)) {
                const double y = grid->point(j).y;
                ymin = std::min(ymin, y);
                ymax = std::max(ymax, y);
            }
            const double area = grid->cell_volume(i);
            if (area <= 0.0) {
                throw std::runtime_error("Invalid triangle area");
            }
            max_rate = std::max(max_rate, (ymax - ymin) / area);
        }
    }

    // max f(s)/s = v_shock. Один шаг по времени для всех сеток и схем.
    REQUIRE(max_rate > 0.0);
    const double dt_max = target / (data->v_shock() * max_rate);
    const size_t n_steps = static_cast<size_t>(std::ceil(tend / dt_max));
    const double dt = tend / static_cast<double>(n_steps);
    std::cout << "dt = " << dt << ", n_steps = " << n_steps << std::endl;

    std::ofstream file("convergence_2d.csv");
    REQUIRE(file.is_open());
    file << std::setprecision(15) << "scheme,N,h,L1,L2,ef,e_delta,c_max,c_approx,dt\n";
    for (const auto& grid: grids) {
        const size_t n = grid->n_cells();
        // На единичном квадрате h = корень из средней площади ячейки
        const double h = 1.0 / std::sqrt(static_cast<double>(n));
        auto run = [&]<Limiter L>(const char* scheme) {
            INFO("Scheme: " << scheme << ", N = " << n);
            ConvergenceSolver<L> worker(grid, dt, data, SaturationBounds::Conservative, true);
            // Для сходимости сохраняем только метрики, без кадров VTK
            const Results r = compute(worker, *data, tend, 0.0, "");
            worker.save_vtk("tri_" + std::to_string(n) + "_" + scheme + ".vtk");
            const auto [s_min, s_max] = worker.saturation_range();
            CHECK(s_min >= -1e-10);
            CHECK(s_max <= 1.0 + 1e-10);
            CHECK(worker.current_time() == Approx(tend).margin(1e-9));
            CHECK(r.max_exact <= target + 1e-10);
            CHECK(r.norm1 >= 0.0);
            CHECK(r.norm1 <= r.norm2 + 1e-12);
            CHECK(r.ef >= 0.0);
            CHECK(r.e_delta >= 0.0);
            file << scheme << "," << n << "," << h << "," << r.norm1 << "," << r.norm2 << "," << r.ef << ","
                 << r.e_delta << "," << r.max_exact << "," << r.max_approx << "," << dt << std::endl;
        };
        run.operator()<Limiter::UPWIND>("UPWIND");
        run.operator()<Limiter::MINMOD>("MINMOD");
        run.operator()<Limiter::VANLEER>("VANLEER");
        std::cout << "N = " << n << ", h = " << h << std::endl;
    }
    file.close();
    REQUIRE(file.good());
}

TEST_CASE("Buckley-Leverett Courant step scan", "[bucklev1-fvm-courant-scan]") {
    const double tend = 0.4;
    auto data = std::make_shared<TestData1D>(0.5);
    auto grid = std::make_shared<Grid1D>(0, 1, 50);
    std::ofstream file("courant_scan.csv");
    REQUIRE(file.is_open());
    file << std::setprecision(15) << "scheme,dt,c_exact,c_approx,L2,s_min,s_max\n";
    auto run = [&]<Limiter L>(const char* scheme) {
        for (int steps : {200, 80, 60, 48, 40, 32, 27, 24, 20, 16}) {
            const double dt = tend / static_cast<double>(steps);
            ConvergenceSolver<L> worker(grid, dt, data);
            double ce = 0.0, ca = 0.0, lo = 0.0, hi = 1.0;
            for (int step = 0; step < steps; ++step) {
                ce = std::max(ce, worker.compute_courant_exact());
                ca = std::max(ca, worker.compute_courant_approx());
                worker.step();
                auto [a,b] = worker.saturation_range();
                lo = std::min(lo,a); hi = std::max(hi,b);
            }
            file << scheme << ',' << dt << ',' << ce << ',' << ca << ','
                 << worker.compute_norm2() << ',' << lo << ',' << hi << std::endl;
            CHECK(std::isfinite(ce));
            CHECK(std::isfinite(ca));
        }
    };
    run.operator()<Limiter::UPWIND>("UPWIND");
    run.operator()<Limiter::MINMOD>("MINMOD");
    run.operator()<Limiter::VANLEER>("VANLEER");
}

namespace {
template<Limiter L>
class CourantRestartSolver : public CourantSolver<L> {
public:
    using CourantSolver<L>::CourantSolver;

    void initialize_exact(double t) {
        this->time_ = t;
        for (size_t i = 0; i < this->ecol_.size(); ++i)
            this->s_[i] = this->test_data_->exact_solution(this->ecol_.points[i], t);
        this->update_bc();
    }
};
}

TEST_CASE("Buckley-Leverett Courant history beyond the stability limit", "[bucklev1-fvm-courant-unstable]") {
    auto data = std::make_shared<TestData1D>(0.5);
    auto grid = std::make_shared<Grid1D>(0, 1, 50);
    auto run = [&]<Limiter L>(const char* name, double dt, int steps) {
        CourantRestartSolver<L> worker(grid, dt, data);
        worker.initialize_exact(0.1);
        std::ofstream file(std::string("courant_unstable_") + name + ".csv");
        REQUIRE(file.is_open());
        file << std::setprecision(15) << "time,c_exact,c_approx,s_min,s_max\n";
        for (int n = 0; n <= steps; ++n) {
            auto [a,b] = worker.saturation_range();
            file << worker.current_time() << "," << worker.compute_courant_exact() << ","
                 << worker.compute_courant_approx() << "," << a << "," << b << "\n";
            if (n < steps) worker.step();
        }
        CHECK(worker.current_time() == Approx(0.4).margin(1e-9));
    };
    run.operator()<Limiter::UPWIND>("UPWIND", 0.025, 12);
    run.operator()<Limiter::MINMOD>("MINMOD", 0.015, 20);
}
