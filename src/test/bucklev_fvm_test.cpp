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
#include "utils/tvd_limiter.hpp"
#include <algorithm>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <cstdlib>
#include <fstream>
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
class BaseProblem {
public:
    virtual ~BaseProblem() = default;

    BaseProblem(std::shared_ptr<IGrid> grid, double dt, std::shared_ptr<BaseTestData> test_data)
        : grid_(grid),
          ecol_(*grid_),
          grad_computer_(std::make_shared<GaussLinearFvmCellGradient>(*grid_, ecol_)),
          dt_(dt),
          test_data_(test_data),
          s_(ecol_.size(), 0.0),
          un_(grid_->n_faces(), 0.0) {

        for (size_t icolloc = 0; icolloc < ecol_.size(); ++icolloc) {
            s_[icolloc] = test_data_->init_solution(ecol_.points[icolloc]);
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
        // fluxes
        std::vector<double> fluxes = compute_face_fluxes(s_);

        // solve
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
        update_bc();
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
};

////////////////////////////////////////////////////////////////////////////////
// ExplicitSolver
////////////////////////////////////////////////////////////////////////////////
template<Limiter L>
class ExplicitSolver : public BaseProblem {
public:
    ExplicitSolver(std::shared_ptr<IGrid> grid, double dt, std::shared_ptr<BaseTestData> data)
        : BaseProblem(grid, dt, data) {}

private:
    std::vector<double> compute_face_fluxes(const std::vector<double>& s) const override {
        std::vector<Vector> grad = grad_computer_->compute(s);

        std::vector<double> fluxes(grid_->n_faces(), 0.0);
        for (size_t iface = 0; iface < grid_->n_faces(); ++iface) {
            auto [left, right] = ecol_.tab_face_colloc(iface);
            double un = un_[iface];
            if (un < 0) {
                std::swap(left, right);
            }

            double r = 0;
            if (ecol_.is_internal_colloc(left) && ecol_.is_internal_colloc(right)) {
                Vector ci = ecol_.points[left];
                Vector cj = ecol_.points[right];
                double s_prev = s[right] - 2 * dot_product(cj - ci, grad[left]);
                r = compute_slope_ratio(s_prev, s[left], s[right]);
            }
            double phi = limiter<L>(r);
            double f_i = test_data_->flux(s[left]);
            double f_j = test_data_->flux(s[right]);
            fluxes[iface] = un * (f_i + 0.5 * phi * (f_j - f_i));
        }
        return fluxes;
    }
};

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
}

////////////////////////////////////////////////////////////////////////////////
// Gravity segregation, homework 3.11
////////////////////////////////////////////////////////////////////////////////
namespace {

// The flux has two extrema of |f'(s)|. The zero of f' is at cbrt(m)/(1+cbrt(m)).
class GravityCaseData : public GravitySegregationData {
public:
    GravityCaseData(double m = 1.0, double G = 1.0, Vector g = {-1, 0, 0})
        : GravitySegregationData(m, G, g) {
        const double a = std::cbrt(m);
        const double smax = a / (1.0 + a);
        peak1_ = golden_section_max_solver([&](double s) { return std::abs(dflux_ds(s)); }, 0.0, smax);
        peak2_ = golden_section_max_solver([&](double s) { return std::abs(dflux_ds(s)); }, smax, 1.0);
    }
    double max_dflux_ds(double s0, double s1) const override {
        const double lo = std::min(s0, s1), hi = std::max(s0, s1);
        double a = std::max(std::abs(dflux_ds(lo)), std::abs(dflux_ds(hi)));
        for (double s : {peak1_, peak2_})
            if (lo < s && s < hi) a = std::max(a, std::abs(dflux_ds(s)));
        return a;
    }
private:
    double peak1_, peak2_;
};

class GravitySolver : public BaseProblem {
public:
    GravitySolver(std::shared_ptr<IGrid> grid, double dt, std::shared_ptr<BaseTestData> data, Limiter l)
        : BaseProblem(grid, dt, data), limiter_(l) {
        for (size_t face : grid_->internal_faces()) {
            auto [i, j] = ecol_.tab_face_colloc(face);
            if (std::abs(un_[face]) > 1e-14)
                faces_.push_back({face, i, j, ecol_.points[j] - ecol_.points[i]});
        }
    }

    double compute_norm1() const {
        double sum = 0, vol = 0;
        for (size_t i = 0; i < grid_->n_cells(); ++i) {
            double v = grid_->cell_volume(i);
            sum += v * std::abs(s_[i] - test_data_->exact_solution(grid_->cell_center(i), time_));
            vol += v;
        }
        return sum / vol;
    }
    double mass() const {
        double ret = 0;
        for (size_t i = 0; i < grid_->n_cells(); ++i) ret += grid_->cell_volume(i) * s_[i];
        return ret;
    }
    double mixed_fraction() const {
        double ret = 0;
        for (size_t i = 0; i < grid_->n_cells(); ++i) ret += grid_->cell_volume(i) * 4*s_[i]*(1-s_[i]);
        return ret;
    }
    double separation_error() const {
        double ret = 0;
        for (size_t i = 0; i < grid_->n_cells(); ++i)
            ret += grid_->cell_volume(i) * std::abs(s_[i] - (grid_->cell_center(i).x < 0.5 ? 1.0 : 0.0));
        return ret;
    }
    std::pair<double,double> saturation_range() const {
        auto [lo,hi]=std::minmax_element(s_.begin(),s_.begin()+grid_->n_cells());
        return {*lo,*hi};
    }
    double value(size_t cell) const { return s_[cell]; }
    void save_numerical(const std::string& path) const {
        grid_->save_vtk(path);
        VtkUtils::add_cell_data(s_, "numerical", path, grid_->n_cells());
    }

private:
    struct Face { size_t iface, i, j; Vector d; };
    Limiter limiter_;
    std::vector<Face> faces_;
    double phi(double r) const {
        switch (limiter_) {
            case Limiter::MINMOD: return limiter<Limiter::MINMOD>(r);
            case Limiter::VANLEER: return limiter<Limiter::VANLEER>(r);
            default: return 0;
        }
    }
    std::vector<double> compute_face_fluxes(const std::vector<double>& s) const override {
        std::vector<Vector> grad;
        if (limiter_ != Limiter::UPWIND) grad = grad_computer_->compute(s);
        std::vector<double> ret(grid_->n_faces(), 0.0);
        for (const auto& face : faces_) {
            const size_t i = face.i, j = face.j;
            const double un = un_[face.iface];
            const double si = s[i], sj = s[j], ds = sj - si;
            const double fi = test_data_->flux(si), fj = test_data_->flux(sj);
            if (std::abs(ds) < 1e-14) {
                ret[face.iface] = un * 0.5*(fi + fj);
                continue;
            }
            const double a = un * (fj-fi)/ds;
            const double alpha = std::abs(un) * test_data_->max_dflux_ds(si, sj);
            double pplus = 0, pminus = 0;
            if (limiter_ != Limiter::UPWIND) {
                const double s_prev = sj - 2*dot_product(face.d, grad[i]);
                const double s_next = si + 2*dot_product(face.d, grad[j]);
                pplus = phi(compute_slope_ratio(s_prev, si, sj));
                pminus = phi(compute_slope_ratio(s_next, sj, si));
            }
            const double nu = 0.5*a*(pminus-pplus) + 0.5*alpha*(2-pplus-pminus);
            // Equation (2.53): the viscosity term has (sj-si), as in the 1D formula.
            // Reversed difference in the printed homework is a sign typo for i -> j.
            ret[face.iface] = un * 0.5*(fi+fj) - 0.5*nu*ds;
        }
        return ret; // zero flux at all impermeable boundaries
    }
};

const std::array<Limiter,3> grav_limiters = {Limiter::UPWIND, Limiter::MINMOD, Limiter::VANLEER};
const std::array<const char*,3> grav_names = {"UPWIND","MINMOD","VANLEER"};

void gravity_check(const GravitySolver& w, double mass0) {
    auto [lo, hi] = w.saturation_range();
    CHECK(std::isfinite(lo));
    CHECK(std::isfinite(hi));
    CHECK(lo >= -1e-9);
    CHECK(hi <= 1+1e-9);
    CHECK(std::abs(w.mass()-mass0) < 1e-10);
}

double gravity_dt(const GravityCaseData& data, size_t n, double G, Vector g, double cfl=0.15) {
    const double v = vector_abs(g);
    const double speed = G * (std::abs(g.x)+std::abs(g.y))/v * data.max_dflux_ds(0,1);
    // choose an integer number of steps per unit time
    return 1.0 / std::ceil(std::max(1.0, static_cast<double>(n)*speed/cfl));
}

void gravity_advance(GravitySolver& w, double t) {
    while (w.current_time() < t - 1e-9) w.step();
}

void gravity_log(std::ostream& f, const GravitySolver& w) {
    auto [lo, hi] = w.saturation_range();
    f << std::setprecision(16) << w.current_time() << ',' << w.mass() << ',' << lo << ',' << hi << ','
      << w.mixed_fraction() << ',' << w.separation_error() << '\n';
}
}

TEST_CASE("Gravity segregation 1D convergence", "[gravity1-fvm-convergence]") {
    auto data = std::make_shared<GravityCaseData>();
    std::filesystem::create_directories("point2");
    std::ofstream csv("point2/convergence.csv");
    REQUIRE(csv.good());
    csv << "scheme,N,dt,L1,L2,mass,min,max\n" << std::setprecision(16);
    const std::vector<size_t> ns={10,20,40,80,160,320,640,1000};
    for (size_t k=0;k<grav_limiters.size();++k) {
        double first_l1=0, first_l2=0, last_l1=0, last_l2=0;
        for (size_t n:ns) {
            auto grid=std::make_shared<Grid1D>(0,1,n);
            const double dt=gravity_dt(*data,n,1,{-1,0,0});
            GravitySolver w(grid,dt,data,grav_limiters[k]);
            const double m0=w.mass();
            gravity_advance(w,1.0);
            gravity_check(w,m0);
            const double l1=w.compute_norm1(), l2=w.compute_norm2();
            CHECK(std::isfinite(l1)); CHECK(std::isfinite(l2));
            if(n==ns.front()){first_l1=l1;first_l2=l2;}
            last_l1=l1; last_l2=l2;
            auto [lo,hi]=w.saturation_range();
            csv << grav_names[k]<<','<<n<<','<<dt<<','<<l1<<','<<l2<<','<<w.mass()<<','<<lo<<','<<hi<<std::endl;
            w.save_vtk("point2/grav1_"+std::string(grav_names[k])+"_"+std::to_string(n)+".vtk");
            std::cout << grav_names[k] << " N=" << n << " L1=" << l1 << " L2=" << l2 << std::endl;
        }
        CHECK(last_l1<first_l1); CHECK(last_l2<first_l2);
    }
}

TEST_CASE("Gravity segregation 1D complete separation", "[gravity1-fvm-separation]") {
    auto data=std::make_shared<GravityCaseData>();
    std::filesystem::create_directories("point3");
    const size_t n=160;
    const double dt=gravity_dt(*data,n,1,{-1,0,0});
    for(size_t k=0;k<grav_limiters.size();++k){
        auto grid=std::make_shared<Grid1D>(0,1,n);
        GravitySolver w(grid,dt,data,grav_limiters[k]);
        const double m0=w.mass();
        const std::string stem="point3/"+std::string(grav_names[k]);
        std::ofstream csv(stem+".csv");
        csv << "t,mass,min,max,mixed,separation_error\n";
        VtkUtils::TimeSeriesWriter writer(stem); writer.set_time_step(dt);
        const std::vector<double> times={0,0.5,1,2,4,8,16,32,64,128,256};
        double stop=0;
        for(double t:times){
            gravity_advance(w,t);
            gravity_check(w,m0);
            gravity_log(csv,w);
            w.save_numerical(writer.add(w.current_time()));
            w.save_numerical(stem+"_t"+std::to_string(t)+".vtk");
            stop=t;
            if (t>=8 && w.separation_error()<0.005) break;
        }
        std::cout<<grav_names[k]<<" separation t="<<stop<<" L1_to_separated="<<w.separation_error()<<" mixed="<<w.mixed_fraction()<<std::endl;
        CHECK(w.separation_error()<=1.0/static_cast<double>(n));
    }
}

TEST_CASE("Gravity segregation regular 2D consistency", "[gravity2-fvm-regular]") {
    auto data=std::make_shared<GravityCaseData>();
    std::filesystem::create_directories("point4");
    const size_t n=100;
    const double dt=gravity_dt(*data,n,1,{-1,0,0});
    std::ofstream csv("point4/comparison.csv");
    csv<<"scheme,t,max_difference,mass1D,mass2D\n"<<std::setprecision(16);
    for(size_t k=0;k<grav_limiters.size();++k){
        auto g1=std::make_shared<Grid1D>(0,1,n);
        auto g2=std::make_shared<RegularGrid2D>(0,1,0,1,n,n);
        GravitySolver w1(g1,dt,data,grav_limiters[k]),w2(g2,dt,data,grav_limiters[k]);
        for(double t:{0.,0.5,1.}){
            gravity_advance(w1,t); gravity_advance(w2,t);
            double err=0;
            for(size_t j=0;j<n;++j)
                for(size_t i=0;i<n;++i)
                    err=std::max(err,std::abs(w1.value(i)-w2.value(j*n+i)));
            CHECK(err<1e-9);
            gravity_check(w1,0.5);gravity_check(w2,0.5);
            csv<<grav_names[k]<<','<<w1.current_time()<<','<<err<<','<<w1.mass()<<','<<w2.mass()<<std::endl;
            std::string suf=std::string(grav_names[k])+"_t"+std::to_string(t)+".vtk";
            w1.save_numerical("point4/1d_"+suf);
            w2.save_numerical("point4/2d_"+suf);
        }
    }
}

TEST_CASE("Gravity segregation parameter studies", "[gravity2-fvm-parameters]") {
    struct Case { const char* name; double m,G; Vector g; };
    const std::vector<Case> cases={
        {"base",1,1,{-1,0,0}},{"m02",0.2,1,{-1,0,0}},{"m5",5,1,{-1,0,0}},{"m10",10,1,{-1,0,0}},
        {"G05",1,0.5,{-1,0,0}},{"G2",1,2,{-1,0,0}},
        {"g15",1,1,{-0.9659258263,-0.2588190451,0}},{"diagonal",1,1,{-1,-1,0}},{"g75",1,1,{-0.2588190451,-0.9659258263,0}},{"vertical",1,1,{0,-1,0}}
    };
    std::filesystem::create_directories("point5");
    const char* only_case = std::getenv("CFD311_CASE");
    const bool final_only = std::getenv("CFD311_FINAL_ONLY") != nullptr;
    const char* end_override = std::getenv("CFD311_END_TIME");
    const double final_time = end_override ? std::stod(end_override) : 10.0;
    std::ofstream csv(final_only ? (only_case ? std::string(end_override ? "point5/parameters_effective_" : "point5/parameters_t10_")+only_case+".csv" : "point5/parameters_t10.csv") : only_case ? "point5/parameters_"+std::string(only_case)+".csv" : "point5/parameters.csv");
    csv<<"case,m,G,gx,gy,t,mass,min,max,mixed,separation_error\n"<<std::setprecision(16);
    const size_t n=100;
    for(const auto& c:cases){
        if (only_case && std::string(only_case) != c.name) continue;
        auto data=std::make_shared<GravityCaseData>(c.m,c.G,c.g);
        auto grid=std::make_shared<RegularGrid2D>(0,1,0,1,n,n);
        double dt=gravity_dt(*data,n,c.G,c.g);
        GravitySolver w(grid,dt,data,Limiter::MINMOD);
        const auto g=c.g/vector_abs(c.g);
        std::unique_ptr<VtkUtils::TimeSeriesWriter> writer;
        if (!final_only) {
            writer=std::make_unique<VtkUtils::TimeSeriesWriter>("point5/"+std::string(c.name));
            writer->set_time_step(dt);
        }
        for(double t : (final_only ? std::vector<double>{final_time} : std::vector<double>{0.,0.5,1.,2.,4.,8.,10.})){
            gravity_advance(w,t);gravity_check(w,0.5);
            csv<<c.name<<','<<c.m<<','<<c.G<<','<<g.x<<','<<g.y<<',';
            gravity_log(csv,w);csv.flush();
            if (writer) w.save_numerical(writer->add(w.current_time()));
            w.save_numerical("point5/"+std::string(c.name)+"_t"+std::to_string(t)+".vtk");
        }
        std::cout<<c.name<<" finished, mass="<<w.mass()<<" mixed="<<w.mixed_fraction()<<std::endl;
    }
}
TEST_CASE("Gravity segregation illustrative profiles", "[gravity-fvm-illustrations]") {
    auto data=std::make_shared<GravityCaseData>();
    std::filesystem::create_directories("illustrations");
    const size_t n=160;
    const double dt0=gravity_dt(*data,n,1,{-1,0,0});
    const double dt=0.1/std::ceil(0.1/dt0);
    GravitySolver early(std::make_shared<Grid1D>(0,1,n),dt,data,Limiter::VANLEER);
    for(double t:{0.1,0.2,0.5}){
        gravity_advance(early,t);
        gravity_check(early,0.5);
        early.save_vtk("illustrations/early_t"+std::to_string(t)+".vtk");
    }
    const size_t nx=100;
    const double d=gravity_dt(*data,nx,1,{-1,0,0});
    GravitySolver w1(std::make_shared<Grid1D>(0,1,nx),d,data,Limiter::VANLEER);
    GravitySolver w2(std::make_shared<RegularGrid2D>(0,1,0,1,nx,nx),d,data,Limiter::VANLEER);
    gravity_advance(w1,1.0); gravity_advance(w2,1.0);
    gravity_check(w1,0.5); gravity_check(w2,0.5);
    w1.save_vtk("illustrations/regular_1d_t1.vtk");
    w2.save_vtk("illustrations/regular_2d_t1.vtk");
    CHECK(w1.compute_norm1()==Approx(w2.compute_norm1()).margin(1e-10));
    CHECK(w1.compute_norm2()==Approx(w2.compute_norm2()).margin(1e-10));
}