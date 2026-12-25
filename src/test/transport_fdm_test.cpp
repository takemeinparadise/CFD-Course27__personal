#include "cfd/debug/tictoc.hpp"
#include "cfd/grid/grid1d.hpp"
#include "cfd/grid/vtk.hpp"
#include "cfd/mat/csrmat.hpp"
#include "cfd/mat/lodmat.hpp"
#include "cfd/mat/sparse_matrix_solver.hpp"
#include "cfd27_test.hpp"
#include "utils/tvd_limiter.hpp"
#include <ranges>
#include <numbers>
#include <format>
#include <filesystem>
#include <array>
#include <fstream>
#include <iomanip>
#include <chrono>

using namespace cfd;

namespace {

class ITestData {
public:
    virtual ~ITestData() = default;

    virtual double init_solution(double x) const = 0;

    double exact_solution(double x, double t) const {
        return init_solution(x - t);
    }
};

////////////////////////////////////////////////////////////////////////////////
// BaseProblem
////////////////////////////////////////////////////////////////////////////////
class BaseProblem {
public:
    virtual ~BaseProblem() {}

    BaseProblem(size_t n_cells, double dt, std::shared_ptr<ITestData> test_data)
        : grid_(0, 1, n_cells),
          h_(1.0 / static_cast<double>(n_cells)),
          dt_(dt),
          test_data_(test_data),
          u_(grid_.n_points()) {
        for (size_t i = 0; i < grid_.n_points(); ++i) {
            u_[i] = test_data_->init_solution(grid_.point(i).x);
        }
    }

    void step() {
        time_ = dt_ * static_cast<double>(++step_index_);
        impl_step();
    }

    void save_vtk(const std::string& filename) {
        // save grid
        grid_.save_vtk(filename);

        // save numerical solution
        VtkUtils::add_point_data(u_, "numerical", filename);

        // save exact solution
        std::vector<double> exact(grid_.n_points());
        for (size_t i = 0; i < grid_.n_points(); ++i) {
            exact[i] = test_data_->exact_solution(grid_.point(i).x, time_);
        }
        VtkUtils::add_point_data(exact, "exact", filename);
    }

    double current_time() const {
        return time_;
    }

    const std::vector<double>& solution() const {
        return u_;
    }

    double compute_norm2() const {
        std::vector<double> diff(u_.size());
        for (size_t i = 0; i < grid_.n_points(); ++i) {
            diff[i] = u_[i] - test_data_->exact_solution(grid_.point(i).x, time_);
        }
        return compute_norm2(diff);
    }

    double compute_norm2(const std::vector<double>& v) const {
        // weights
        std::vector<double> w(grid_.n_points(), h_);
        w.front() = w.back() = h_ / 2.0;

        // sum
        double sum = 0;
        for (size_t i = 0; i < w.size(); ++i) {
            sum += w[i] * pow2(v[i]);
        }

        double len = grid_.point(grid_.n_points() - 1).x - grid_.point(0).x;
        return std::sqrt(sum / len);
    }

protected:
    void set_boundary_values(std::vector<double>& values) const {
        values.front() = test_data_->exact_solution(grid_.point(0).x, time_);
        values.back() = test_data_->exact_solution(grid_.point(grid_.n_points() - 1).x, time_);
    }

    const Grid1D grid_;
    const double h_;
    const double dt_;
    const std::shared_ptr<ITestData> test_data_;
    std::vector<double> u_;
    double time_ = 0;
    size_t step_index_ = 0;

private:
    virtual void impl_step() = 0;
};

class GaussData : public ITestData {
    static constexpr double SIGMA = 0.1;

public:
    double init_solution(double x) const override {
        return std::exp(-pow2(x / SIGMA));
    };
};

class SinData : public ITestData { // task_3

public:
    double init_solution(double x) const override {
        return std::sin(4.0 * std::numbers::pi * x);
    };
};

class StepData : public ITestData { // task_3
    static constexpr double SIGMA = 0.1;
public:
    double init_solution(double x) const override {
        return std::abs(x) <= SIGMA + 1e-12 ? 1.0 : 0.0;
    };
};

///////////////////////////////////////////////////////////////////////////////
// Explicit transport 1D solver
///////////////////////////////////////////////////////////////////////////////

// Unit transport velocity, as in ITestData::exact_solution.
template<Limiter L>
double antidiffusive_flux(const std::vector<double>& u, size_t i) {
    double r = compute_slope_ratio(u[i - 1], u[i], u[i + 1]);
    return limiter<L>(r) * ((u[i] + u[i + 1]) / 2.0 - u[i]);
}

enum class FluxMode { Standard, SkipZeroAntidiffusion };

template<Limiter L, FluxMode mode = FluxMode::Standard>
class ExplicitScheme : public BaseProblem {
public:
    ExplicitScheme(size_t n_cells, double dt, std::shared_ptr<ITestData> test_data)
        : BaseProblem(n_cells, dt, test_data) {}

private:
    void impl_step() override {
        std::vector<double> fp = u_;
        if constexpr (mode == FluxMode::Standard || L != Limiter::UPWIND) {
            for (size_t i = 1; i + 1 < fp.size(); ++i) {
                fp[i] += antidiffusive_flux<L>(u_, i);
            }
        }

        set_boundary_values(u_);
        for (size_t i = 1; i < grid_.n_points() - 1; ++i) {
            u_[i] = u_[i] - dt_ / h_ * (fp[i] - fp[i - 1]);
        }
    }
};

///////////////////////////////////////////////////////////////////////////////
// Common time step for all theta schemes
///////////////////////////////////////////////////////////////////////////////
class ThetaSchemeBase : public BaseProblem {
public:
    ThetaSchemeBase(size_t n_cells, double dt, double theta, std::shared_ptr<ITestData> test_data)
        : BaseProblem(n_cells, dt, test_data), theta_(theta) {}

    size_t max_iters() const {
        return max_iters_;
    }

    double mean_iters() const {
        return time_steps_ ? static_cast<double>(total_iters_) / static_cast<double>(time_steps_) : 0.0;
    }

protected:
    const double theta_;

private:
    static constexpr double ITERATION_EPS = 1e-6;
    static constexpr size_t MAX_ITER = 100;
    size_t time_steps_ = 0;
    size_t total_iters_ = 0;
    size_t max_iters_ = 0;

    virtual std::vector<double> build_rhs() const = 0;
    virtual std::vector<double> compute_residual(const std::vector<double>& rhs) = 0;
    virtual void solve_correction(const std::vector<double>& residual, std::vector<double>& delta) = 0;

    void impl_step() override final {
        // Form the right-hand side before updating the boundary values.
        auto rhs = build_rhs();
        set_boundary_values(rhs);
        u_.front() = rhs.front();
        u_.back() = rhs.back();

        double norm = 0.0;
        for (size_t iter = 0; iter < MAX_ITER; ++iter) {
            const auto residual = compute_residual(rhs);
            norm = compute_norm2(residual);
            if (!std::isfinite(norm)) throw std::runtime_error("Non-finite residual");
            if (norm < ITERATION_EPS) {
                ++time_steps_;
                total_iters_ += iter;
                max_iters_ = std::max(max_iters_, iter);
                return;
            }

            std::vector<double> delta(u_.size(), 0.0);
            solve_correction(residual, delta);
            std::ranges::transform(u_, delta, u_.begin(), std::plus<double>());
        }
        throw std::runtime_error("Max iteration reached with r = " + std::to_string(norm));
    }
};

///////////////////////////////////////////////////////////////////////////////
// Matrix assembly shared by the two original preconditioners
///////////////////////////////////////////////////////////////////////////////
template<Limiter L>
class MatrixThetaScheme : public ThetaSchemeBase {
public:
    MatrixThetaScheme(size_t n_cells, double dt, double theta, std::shared_ptr<ITestData> test_data)
        : ThetaSchemeBase(n_cells, dt, theta, test_data),
          E_(init_build_e()),
          L_(init_build_l()),
          B_(init_build_b()) {}

protected:
    static constexpr int SOLVER_MAX_ITER = 100;
    static constexpr double SOLVER_EPS = 1e-8;
    const LodMatrix E_;
    const LodMatrix L_;
    const LodMatrix B_;
    LodMatrix lhs_{0};

private:
    LodMatrix init_build_e() const {
        LodMatrix ret(grid_.n_points());
        for (size_t i = 0; i < ret.n_rows(); ++i) {
            ret.set_value(i, i, 1.0);
        }
        return ret;
    };

    LodMatrix init_build_l() const {
        LodMatrix ret(grid_.n_points());
        for (size_t i = 1; i < ret.n_rows(); ++i) {
            ret.set_value(i, i, -1.0 / h_);
            ret.set_value(i, i - 1, 1.0 / h_);
        }
        return ret;
    };

    LodMatrix init_build_b() const {
        auto ret = LodMatrix::sum(1.0, -dt_ * theta_, E_, L_);
        // bc
        ret.set_unit_row(0);
        ret.set_unit_row(grid_.n_points() - 1);
        return ret;
    };

    LodMatrix build_antidiffusion(const std::vector<double>& u) const {
        LodMatrix ret(grid_.n_points());

        // F(r)
        std::vector<double> lim_values(grid_.n_points(), 0.0);
        for (size_t i = 1; i < grid_.n_points() - 1; ++i) {
            double r = compute_slope_ratio(u[i - 1], u[i], u[i + 1]);
            lim_values[i] = limiter<L>(r);
        }

        for (size_t i = 1; i < grid_.n_points() - 1; ++i) {
            ret.set_value(i, i, (lim_values[i] + lim_values[i - 1]) / 2.0 / h_);
            ret.set_value(i, i - 1, -(lim_values[i - 1]) / 2.0 / h_);
            ret.set_value(i, i + 1, -(lim_values[i]) / 2.0 / h_);
        }

        return ret;
    }

    std::vector<double> build_rhs() const override {
        LodMatrix r1 = LodMatrix::sum(1.0, dt_ * (1 - theta_), E_, L_);
        LodMatrix fa = build_antidiffusion(u_);
        LodMatrix r2 = LodMatrix::sum(1.0, dt_ * (1 - theta_), r1, fa);
        return r2.mult_vec(u_);
    }

    std::vector<double> compute_residual(const std::vector<double>& rhs) override {
        LodMatrix fa = build_antidiffusion(u_);
        lhs_ = LodMatrix::sum(1.0, -dt_ * theta_, B_, fa);
        std::vector<double> residual(u_.size());
        std::ranges::transform(rhs, lhs_.mult_vec(u_), residual.begin(), std::minus<double>());
        return residual;
    }
};

template<Limiter L>
class ThetaScheme_UpwindPreconditioner : public MatrixThetaScheme<L> {
public:
    ThetaScheme_UpwindPreconditioner(size_t n_cells, double dt, double theta, std::shared_ptr<ITestData> test_data)
        : MatrixThetaScheme<L>(n_cells, dt, theta, test_data),
          solver_(this->SOLVER_MAX_ITER, this->SOLVER_EPS) {
        solver_.set_matrix(this->B_.to_csr());
    }

private:
    AmgcMatrixSolver solver_;

    void solve_correction(const std::vector<double>& residual, std::vector<double>& delta) override {
        solver_.solve(residual, delta);
    }
};

template<Limiter L>
class ThetaScheme_FullPreconditioner : public MatrixThetaScheme<L> {
public:
    using MatrixThetaScheme<L>::MatrixThetaScheme;

private:
    void solve_correction(const std::vector<double>& residual, std::vector<double>& delta) override {
        AmgcMatrixSolver::solve_slae(this->lhs_.to_csr(), residual, delta,
                                     this->SOLVER_MAX_ITER, this->SOLVER_EPS);
    }
};

///////////////////////////////////////////////////////////////////////////////
// Task 5. Matrix-free theta scheme with the upwind preconditioner (section 2.5.4.3)
///////////////////////////////////////////////////////////////////////////////
template<Limiter L>
class MatrixFreeUpwindScheme : public ThetaSchemeBase {
public:
    MatrixFreeUpwindScheme(size_t n_cells, double dt, double theta, std::shared_ptr<ITestData> test_data)
        : ThetaSchemeBase(n_cells, dt, theta, test_data) {
        if constexpr (L != Limiter::UPWIND) {
            antidiffusion_.resize(u_.size());
            update_antidiffusion();
        }
    }

private:
    // Antidiffusive flux at i + 1/2. The flux at the left boundary is zero.
    std::vector<double> antidiffusion_;

    void update_antidiffusion() {
        for (size_t i = 1; i + 1 < u_.size(); ++i) {
            antidiffusion_[i] = antidiffusive_flux<L>(u_, i);
        }
    }

    // Apply one row of K(u) = L + F^a(u) without assembling a matrix.
    double transport(size_t i) const {
        double value = u_[i - 1] - u_[i];
        if constexpr (L != Limiter::UPWIND) {
            value += antidiffusion_[i - 1] - antidiffusion_[i];
        }
        return value / h_;
    }

    std::vector<double> build_rhs() const override {
        // The last residual evaluation saved the fluxes of the converged layer.
        std::vector<double> rhs = u_;
        for (size_t i = 1; i + 1 < u_.size(); ++i) {
            rhs[i] += (1.0 - theta_) * dt_ * transport(i);
        }
        return rhs;
    }

    std::vector<double> compute_residual(const std::vector<double>& rhs) override {
        if constexpr (L != Limiter::UPWIND) {
            update_antidiffusion();
        }
        std::vector<double> residual(u_.size(), 0.0);
        for (size_t i = 1; i + 1 < u_.size(); ++i) {
            residual[i] = rhs[i] - u_[i] + theta_ * dt_ * transport(i);
        }
        return residual;
    }

    void solve_correction(const std::vector<double>& residual, std::vector<double>& delta) override {
        // B is lower bidiagonal for U=1. Forward Gauss-Seidel solves it exactly in one sweep.
        const double lower = -theta_ * dt_ / h_;
        const double diagonal = 1.0 - lower;
        for (size_t i = 1; i + 1 < delta.size(); ++i) {
            delta[i] = (residual[i] - lower * delta[i - 1]) / diagonal;
        }
    }
};

} // namespace

void compute(BaseProblem& worker, const std::string& out_file, double save_dt, double tend) { // task_1
    // non-stationary saver
    std::unique_ptr<VtkUtils::TimeSeriesWriter> writer;
    if (!out_file.empty()) {
        writer = std::make_unique<VtkUtils::TimeSeriesWriter>(out_file);
        writer->set_time_step(save_dt);
        std::string out_filename = writer->add(0);
        worker.save_vtk(out_filename);
    }

    while (worker.current_time() < tend - 1e-6) {
        // solve problem
        worker.step();

        // export solution to vtk
        if (writer) {
            if (auto fn = writer->add(worker.current_time()); !fn.empty()) {
                worker.save_vtk(fn);
            }
        }
    }
}

TEST_CASE("Transport 1D fdm solver", "[transport1-fdm]") {
    std::cout << std::endl << "--- cfd_test [transport1-fdm] --- " << std::endl;
    // parameters
    const double tend = 0.5;
    const double dt = 1e-2;
    const double save_dt = 0.05;
    const size_t n_cells = 20;

    auto test = std::make_shared<GaussData>();

    // =========== EXPLICIT worker
    {
        // UPWIND
        ExplicitScheme<Limiter::UPWIND> worker(n_cells, dt, test);
        compute(worker, "transport1", save_dt, tend);
        double norm = worker.compute_norm2();
        std::cout << n_cells << " " << norm << std::endl;
        CHECK(norm == Approx(0.193719381).margin(1e-5));
    }
    {
        // MINMOD
        ExplicitScheme<Limiter::MINMOD> worker(n_cells, dt, test);
        compute(worker, "transport1", save_dt, tend);
        double norm = worker.compute_norm2();
        std::cout << n_cells << " " << norm << std::endl;
        CHECK(norm == Approx(0.1172775615).margin(1e-5));
    }

    // =========== THETA worker
    {
        // EXPLICIT + UPWIND
        ThetaScheme_FullPreconditioner<Limiter::UPWIND> worker(n_cells, dt, 0.0, test);
        compute(worker, "transport1", save_dt, tend);
        double norm = worker.compute_norm2();
        std::cout << n_cells << " " << norm << std::endl;
        CHECK(norm == Approx(0.193719381).margin(1e-5));
    }

    {
        // EXPLICIT + MINMOD
        ThetaScheme_FullPreconditioner<Limiter::MINMOD> worker(n_cells, dt, 0.0, test);
        compute(worker, "transport1", save_dt, tend);
        double norm = worker.compute_norm2();
        std::cout << n_cells << " " << norm << std::endl;
        CHECK(norm == Approx(0.1172775615).margin(1e-5));
    }

    {
        // IMPLICIT + UPWIND
        ThetaScheme_FullPreconditioner<Limiter::UPWIND> worker(n_cells, dt, 1.0, test);
        compute(worker, "transport1", save_dt, tend);
        double norm = worker.compute_norm2();
        std::cout << n_cells << " " << norm << std::endl;
        CHECK(norm == Approx(0.2235033611).margin(1e-5));
    }

    {
        // CRANK-NICOLSON + UPWIND
        ThetaScheme_FullPreconditioner<Limiter::UPWIND> worker(n_cells, dt, 0.5, test);
        compute(worker, "transport1", save_dt, tend);
        double norm = worker.compute_norm2();
        std::cout << n_cells << " " << norm << std::endl;
        CHECK(norm == Approx(0.2101423661).margin(1e-5));
    }

    {
        // CRANK-NICOLSON + MINMOD
        double dt1 = 1e-3;
        size_t n_cells1 = 100;
        ThetaScheme_FullPreconditioner<Limiter::MINMOD> worker(n_cells1, dt1, 0.5, test);
        compute(worker, "transport1", save_dt, tend);
        double norm = worker.compute_norm2();
        std::cout << n_cells << " " << norm << std::endl;
        CHECK(norm == Approx(0.0235738243).margin(1e-5));
    }
}


namespace {
constexpr double TEND38=0.5;
enum class TransportCase { Gauss, Sin, Step };
std::shared_ptr<ITestData> data38(TransportCase kind) {
    if(kind==TransportCase::Gauss) return std::make_shared<GaussData>();
    if(kind==TransportCase::Sin) return std::make_shared<SinData>();
    return std::make_shared<StepData>();
}
std::string case_name38(TransportCase kind) {
    if(kind==TransportCase::Gauss) return "gauss";
    if(kind==TransportCase::Sin) return "sin";
    return "step";
}
enum class Method38 { ExplicitUpwind, ImplicitUpwind, ExplicitMinmod, ExplicitSuperbee, CnMinmod, CnCentral };
std::string method_name38(Method38 m) {
    switch(m) {
        case Method38::ExplicitUpwind: return "Explicit_Upwind";
        case Method38::ImplicitUpwind: return "Implicit_Upwind";
        case Method38::ExplicitMinmod: return "Explicit_Minmod";
        case Method38::ExplicitSuperbee: return "Explicit_Superbee";
        case Method38::CnMinmod: return "CN_Minmod";
        case Method38::CnCentral: return "CN_Central";
    }
    throw std::runtime_error("Unknown method");
}
std::unique_ptr<BaseProblem> worker38(Method38 m,size_t n,double dt,const std::shared_ptr<ITestData>& data,bool optimized) {
    switch(m) {
        case Method38::ExplicitUpwind:
            if(optimized) return std::make_unique<ExplicitScheme<Limiter::UPWIND,FluxMode::SkipZeroAntidiffusion>>(n,dt,data);
            return std::make_unique<ExplicitScheme<Limiter::UPWIND>>(n,dt,data);
        case Method38::ExplicitMinmod: return std::make_unique<ExplicitScheme<Limiter::MINMOD>>(n,dt,data);
        case Method38::ExplicitSuperbee: return std::make_unique<ExplicitScheme<Limiter::SUPERBEE>>(n,dt,data);
        case Method38::ImplicitUpwind:
            if(optimized) return std::make_unique<MatrixFreeUpwindScheme<Limiter::UPWIND>>(n,dt,1.0,data);
            return std::make_unique<ThetaScheme_FullPreconditioner<Limiter::UPWIND>>(n,dt,1.0,data);
        case Method38::CnMinmod:
            if(optimized) return std::make_unique<MatrixFreeUpwindScheme<Limiter::MINMOD>>(n,dt,0.5,data);
            return std::make_unique<ThetaScheme_FullPreconditioner<Limiter::MINMOD>>(n,dt,0.5,data);
        case Method38::CnCentral: return std::make_unique<ThetaScheme_FullPreconditioner<Limiter::CENTRAL>>(n,dt,0.5,data);
    }
    throw std::runtime_error("Unknown method");
}
using Field38=std::pair<std::string,const std::vector<double>*>;
void vtk38(const std::string& path,size_t n,double t,const ITestData& data,const std::vector<Field38>& fields) {
    std::ofstream out(path);
    REQUIRE(out.good());
    out<<std::setprecision(17)<<"# vtk DataFile Version 3.0\nTransport solution\nASCII\nDATASET UNSTRUCTURED_GRID\nPOINTS "<<n+1<<" double\n";
    for(size_t i=0;i<=n;++i) out<<static_cast<double>(i)/static_cast<double>(n)<<" 0 0\n";
    out<<"CELLS "<<n<<' '<<3*n<<'\n';
    for(size_t i=0;i<n;++i) out<<"2 "<<i<<' '<<i+1<<'\n';
    out<<"CELL_TYPES "<<n<<'\n';
    for(size_t i=0;i<n;++i) out<<"3\n";
    out<<"POINT_DATA "<<n+1<<"\nSCALARS exact double 1\nLOOKUP_TABLE default\n";
    for(size_t i=0;i<=n;++i) out<<data.exact_solution(static_cast<double>(i)/static_cast<double>(n),t)<<'\n';
    for(const auto& [name,values]:fields) {
        REQUIRE(values->size()==n+1);
        out<<"SCALARS "<<name<<" double 1\nLOOKUP_TABLE default\n";
        for(double v:*values) out<<v<<'\n';
    }
}
void run_steps38(BaseProblem& w,size_t steps) {
    for(size_t k=0;k<steps;++k) {
        w.step();
        if((k+1)%100==0 || k+1==steps) {
            for(double x:w.solution())
                if(!std::isfinite(x)||std::abs(x)>1e100) throw std::runtime_error("Divergence (solution is non-finite or exceeds 1e100)");
        }
    }
}
double difference38(const BaseProblem& a,const BaseProblem& b) {
    std::vector<double> diff(a.solution().size());
    std::ranges::transform(a.solution(),b.solution(),diff.begin(),std::minus<double>());
    return a.compute_norm2(diff);
}
void dynamic38(TransportCase kind) {
    const size_t n=20, steps=50;
    constexpr double dt=.01, save_dt=.05;
    auto data=data38(kind);
    const std::string stem="transport_"+case_name38(kind);
    const std::array<Method38,4> methods{Method38::ExplicitUpwind,Method38::ImplicitUpwind,Method38::CnMinmod,Method38::CnCentral};
    std::vector<std::unique_ptr<BaseProblem>> workers;
    for(auto m:methods) workers.push_back(worker38(m,n,dt,data,false));
    VtkUtils::TimeSeriesWriter writer(stem); writer.set_time_step(save_dt);
    std::ofstream csv(stem+"_profiles.csv"), summary(stem+"_norms.csv");
    REQUIRE(csv.good()); REQUIRE(summary.good());
    csv<<std::setprecision(17)<<"time,x,exact"; for(auto m:methods) csv<<','<<method_name38(m); csv<<'\n';
    summary<<std::setprecision(17)<<"method,L2,min,max\n";
    for(size_t k=0;k<=steps;++k) {
        if(k>0) for(auto& w:workers) w->step();
        if(k%5!=0) continue;
        double t=static_cast<double>(k)*dt;
        std::vector<Field38> fields;
        for(size_t i=0;i<methods.size();++i) fields.emplace_back(method_name38(methods[i]),&workers[i]->solution());
        std::string path=writer.add(t,true);
        vtk38(path,n,t,*data,fields);
        for(size_t i=0;i<=n;++i) {
            double x=static_cast<double>(i)/static_cast<double>(n);
            csv<<t<<','<<x<<','<<data->exact_solution(x,t);
            for(const auto& w:workers) csv<<','<<w->solution()[i];
            csv<<'\n';
        }
    }
    for(size_t i=0;i<methods.size();++i) {
        auto& w=*workers[i]; double norm=w.compute_norm2();
        REQUIRE(std::isfinite(norm));
        auto mm=std::minmax_element(w.solution().begin(),w.solution().end());
        summary<<method_name38(methods[i])<<','<<norm<<','<<*mm.first<<','<<*mm.second<<'\n';
        std::cout<<stem<<" "<<method_name38(methods[i])<<" L2="<<norm<<std::endl;
    }
}
bool cfl_guaranteed38(Method38 method,double c) {
    // Sufficient TVD bounds from the lecturer's flux formula. Minmod has Phi(r)/r <= 1.
    if(method==Method38::ExplicitUpwind) return c<=1.0+1e-12;
    if(method==Method38::ExplicitMinmod) return c<=2.0/3.0+1e-12;
    if(method==Method38::ExplicitSuperbee) return c<=.5+1e-12;
    return true;
}
void convergence38(TransportCase kind) {
    const std::array<size_t,17> ns{10,20,40,80,160,320,640,1000,2000,4000,5000,5100,6000,7000,8000,9000,10000};
    const std::array<Method38,5> methods{Method38::ExplicitUpwind,Method38::ImplicitUpwind,Method38::ExplicitMinmod,Method38::ExplicitSuperbee,Method38::CnMinmod};
    constexpr double dt=1e-4; const size_t steps=5000;
    auto data=data38(kind); const std::string name=case_name38(kind);
    std::ofstream out("convergence_"+name+".csv"); REQUIRE(out.good());
    out<<std::setprecision(17)<<"method,N,h,dt,CFL,L2,min,max,time_reached,TVD_bound,status\n";
    for(size_t n:ns) for(auto m:methods) {
        auto w=worker38(m,n,dt,data,true);
        double c=static_cast<double>(n)*dt, norm=0, time=0;
        bool success=true;
        std::string status="ok";
        try {run_steps38(*w,steps); norm=w->compute_norm2(); if(!std::isfinite(norm)) throw std::runtime_error("non-finite L2");}
        catch(const std::runtime_error& error) {success=false; status=error.what(); std::replace(status.begin(),status.end(),',',';');}
        time=w->current_time();
        const auto mm=std::minmax_element(w->solution().begin(),w->solution().end());
        out<<method_name38(m)<<','<<n<<','<<1.0/static_cast<double>(n)<<','<<dt<<','<<c<<',';
        if(success) out<<norm;
        out<<','<<*mm.first<<','<<*mm.second<<','<<time<<','<<(cfl_guaranteed38(m,c)?"yes":"no")<<','<<status<<std::endl;
        if(success) {
            const std::string file=name+"_"+method_name38(m)+"_N="+std::to_string(n)+".vtk";
            vtk38(file,n,time,*data,{{"numerical",&w->solution()}});
        }
        std::cout<<name<<" "<<method_name38(m)<<" N="<<n<<" "<<status<<" L2="<<(success?norm:0.0)<<std::endl;
    }
}
double integrate_time38(BaseProblem& w,size_t steps) {
    auto start=std::chrono::steady_clock::now();
    run_steps38(w,steps);
    return std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
}

void iterations38() {
    auto data=data38(TransportCase::Gauss);
    std::ofstream csv("iteration_comparison.csv"); REQUIRE(csv.good());
    csv<<std::setprecision(17)<<"N,dt,CFL,theta,full_mean,full_max,upwind_mean,upwind_max,full_L2,upwind_L2,L2_difference,full_seconds,upwind_seconds,full_status,upwind_status,full_time,upwind_time\n";
    const std::array<std::pair<size_t,double>,11> settings{{{20,1e-3},{100,1e-3},{500,1e-3},{1000,1e-3},{500,1e-4},{1000,1e-4},{2000,1e-4},{4000,1e-4},{5000,1e-4},{7000,1e-4},{10000,1e-4}}};
    size_t successful=0;
    auto attempt=[](BaseProblem& w,size_t steps,double& secs) {
        const auto start=std::chrono::steady_clock::now();
        std::string status="ok";
        try { run_steps38(w,steps); } catch(const std::runtime_error& error) { status=error.what(); std::replace(status.begin(),status.end(),',',';'); }
        secs=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        return status;
    };
    for(auto [n,dt]:settings) for(double theta: {0.5,1.0}) {
        size_t steps=static_cast<size_t>(std::llround(TEND38/dt));
        ThetaScheme_FullPreconditioner<Limiter::MINMOD> full(n,dt,theta,data);
        ThetaScheme_UpwindPreconditioner<Limiter::MINMOD> upw(n,dt,theta,data);
        double tf=0,tu=0;
        const std::string sf=attempt(full,steps,tf), su=attempt(upw,steps,tu);
        csv<<n<<','<<dt<<','<<static_cast<double>(n)*dt<<','<<theta<<','<<full.mean_iters()<<','<<full.max_iters()<<','<<upw.mean_iters()<<','<<upw.max_iters()<<',';
        if(sf=="ok") csv<<full.compute_norm2();
        csv<<','; if(su=="ok") csv<<upw.compute_norm2();
        csv<<',';
        if(sf=="ok" && su=="ok") {
            double diff=difference38(full,upw); csv<<diff;
            INFO("N="<<n<<" dt="<<dt<<" theta="<<theta); CHECK(diff<1e-4); ++successful;
        }
        csv<<','<<tf<<','<<tu<<','<<sf<<','<<su<<','<<full.current_time()<<','<<upw.current_time()<<std::endl;
        const std::string stem="iter_N="+std::to_string(n)+"_dt="+std::to_string(dt)+"_theta="+std::to_string(theta);
        std::vector<Field38> fields;
        if(sf=="ok")fields.emplace_back("full",&full.solution());
        if(su=="ok")fields.emplace_back("upwind",&upw.solution());
        if(!fields.empty())vtk38(stem+".vtk",n,TEND38,*data,fields);
        std::cout<<stem<<" full="<<full.mean_iters()<<" ("<<sf<<") upwind="<<upw.mean_iters()<<" ("<<su<<")"<<std::endl;
    }
    REQUIRE(successful>0);
}
void benchmarks38() {
    auto data=data38(TransportCase::Gauss); std::ofstream csv("performance.csv"); REQUIRE(csv.good());
    csv<<std::setprecision(17)<<"method,N,dt,CFL,before_seconds,after_seconds,speedup,L2_before,L2_after,L2_difference\n";
    const std::array<std::pair<size_t,double>,6> settings{{{100,1e-3},{500,1e-3},{1000,1e-4},{2000,1e-4},{5000,1e-4},{10000,1e-4}}};
    for(auto [n,dt]:settings) {
        size_t steps=static_cast<size_t>(std::llround(TEND38/dt));
        auto compare=[&](const std::string& name,BaseProblem& before,BaseProblem& after) {
            double tb=integrate_time38(before,steps),ta=integrate_time38(after,steps),diff=difference38(before,after);
            csv<<name<<','<<n<<','<<dt<<','<<static_cast<double>(n)*dt<<','<<tb<<','<<ta<<','<<tb/ta<<','<<before.compute_norm2()<<','<<after.compute_norm2()<<','<<diff<<std::endl;
            INFO(name<<" N="<<n);CHECK(diff<1e-4);
            vtk38("perf_"+name+"_N="+std::to_string(n)+".vtk",n,TEND38,*data,{{"before",&before.solution()},{"after",&after.solution()}});
            std::cout<<name<<" N="<<n<<" speedup="<<tb/ta<<std::endl;
        };
        {
            ExplicitScheme<Limiter::UPWIND> before(n,dt,data);
            ExplicitScheme<Limiter::UPWIND,FluxMode::SkipZeroAntidiffusion> after(n,dt,data);
            compare("Explicit_Upwind",before,after);
        }
        {
            ThetaScheme_UpwindPreconditioner<Limiter::UPWIND> before(n,dt,1.0,data);
            MatrixFreeUpwindScheme<Limiter::UPWIND> after(n,dt,1.0,data);
            compare("Implicit_Upwind",before,after);
        }
        for(double theta:{0.5,1.0}) {
            ThetaScheme_UpwindPreconditioner<Limiter::MINMOD> before(n,dt,theta,data);
            MatrixFreeUpwindScheme<Limiter::MINMOD> after(n,dt,theta,data);
            compare(theta<1.0?"CN_Minmod":"Implicit_Minmod",before,after);
        }
    }
}
}
TEST_CASE("Homework 3.8 point 1: Gauss dynamics","[.][fdm38-point1]"){dynamic38(TransportCase::Gauss);}
TEST_CASE("Homework 3.8 point 2: Gauss convergence","[.][fdm38-point2]"){convergence38(TransportCase::Gauss);}
TEST_CASE("Homework 3.8 point 3: sine","[.][fdm38-point3-sin]"){dynamic38(TransportCase::Sin);convergence38(TransportCase::Sin);}
TEST_CASE("Homework 3.8 point 3: step","[.][fdm38-point3-step]"){dynamic38(TransportCase::Step);convergence38(TransportCase::Step);}
TEST_CASE("Homework 3.8 point 4: iteration counts","[.][fdm38-point4]"){iterations38();}
TEST_CASE("Homework 3.8 point 5: timings","[.][fdm38-point5]"){benchmarks38();}
