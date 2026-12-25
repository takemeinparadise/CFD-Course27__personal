#include "cfd/debug/printer.hpp"
#include "cfd/debug/saver.hpp"
#include "cfd/fem/elem1d/segment_linear.hpp"
#include "cfd/fem/elem2d/quadrangle_linear.hpp"
#include "cfd/fem/elem2d/triangle_linear.hpp"
#include "cfd/fem/fem_assembler.hpp"
#include "cfd/fem/fem_sorted_cell_info.hpp"
#include "cfd/grid/grid1d.hpp"
#include "cfd/grid/regular_grid2d.hpp"
#include "cfd/grid/unstructured_grid2d.hpp"
#include "cfd/grid/vtk.hpp"
#include "cfd/mat/csrmat.hpp"
#include "cfd/mat/sparse_matrix_solver.hpp"
#include "cfd/numeric_integration/numeric_integration.hpp"
#include "cfd27_test.hpp"
#include "test/utils/filesystem.hpp"
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>

using namespace cfd;

namespace {

class ITestData {
public:
    virtual ~ITestData() = default;
    virtual double exact_solution(Point p) const = 0;
    virtual double f(Point p) const = 0;
    virtual double dudn(Point p) const = 0;
    virtual double dudn_alpha(Point p) const = 0;
    virtual double dudn_beta(Point p) const = 0;
};

class BaseProblem {
public:
    virtual ~BaseProblem() = default;

    BaseProblem(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data, const FemAssembler& fem);

    double solve();

    void save_vtk(const std::string& filename) const;

protected:
    virtual std::vector<size_t> dirichlet_faces() const {
        return {};
    }
    virtual std::vector<size_t> neumann_faces() const {
        return {};
    }

    virtual std::vector<size_t> robin_faces() const { return {}; }
    std::vector<double> element_robin_matrix(const FemElement& el) const;
    std::vector<double> face_robin_vector(const FemElement& el) const;

    std::shared_ptr<IGrid> grid_;
    std::shared_ptr<ITestData> test_data_;
    FemAssembler fem_;
    std::vector<double> u_;

    std::vector<double> element_mass_matrix(const FemElement& el) const;
    std::vector<double> element_stiffness_matrix(const FemElement& el) const;
    std::vector<double> face_neumann_vector(const FemElement& el) const;

    CsrMatrix approximate_lhs() const;
    std::vector<double> approximate_rhs() const;
    double compute_norm2() const;
};

BaseProblem::BaseProblem(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data, const FemAssembler& fem)
    : grid_(grid),
      test_data_(test_data),
      fem_(fem) {}

double BaseProblem::solve() {
    // 1. build SLAE
    CsrMatrix mat = approximate_lhs();
    std::vector<double> rhs = approximate_rhs();
    // 2. solve SLAE
    AmgcMatrixSolver solver({{"precond.relax.type", "gauss_seidel"}, {"solver.tol", "1e-10"}});
    solver.set_matrix(mat);
    solver.solve(rhs, u_);
    // 3. compute norm2
    return compute_norm2();
}

void BaseProblem::save_vtk(const std::string& filename) const {
    // save grid
    grid_->save_vtk(filename);
    // save numerical solution
    VtkUtils::add_point_data(u_, "numerical", filename, grid_->n_points());
    // save exact solution
    std::vector<double> exact(grid_->n_points());
    for (size_t i = 0; i < grid_->n_points(); ++i) {
        exact[i] = test_data_->exact_solution(grid_->point(i));
    }
    VtkUtils::add_point_data(exact, "exact", filename, grid_->n_points());
}

CsrMatrix BaseProblem::approximate_lhs() const {
    CsrMatrix ret = fem_.zero_matrix();
    // internal
    for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
        auto [ielem, elem] = fem_.internal_element(icell);
        std::vector<double> local_stiff = element_stiffness_matrix(elem);
        fem_.add_to_global_matrix(ielem, local_stiff, ret.vals);
    }

    // Robin boundary matrix
    for (size_t iface: robin_faces()) {
        auto [ielem, elem] = fem_.boundary_element(iface);
        fem_.add_to_global_matrix(ielem, element_robin_matrix(elem), ret.vals);
    }

    // Dirichlet bc
    for (size_t iface: dirichlet_faces()) {
        auto [ielem, elem] = fem_.boundary_element(iface);
        for (size_t ibas: fem_.tab_elem_basis(ielem)) {
            ret.set_unit_row(ibas);
        }
    }

    return ret;
}

std::vector<double> BaseProblem::approximate_rhs() const {
    // mass matrix
    CsrMatrix mass = fem_.zero_matrix();
    for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
        auto [ielem, elem] = fem_.internal_element(icell);
        std::vector<double> local_mass = element_mass_matrix(elem);
        fem_.add_to_global_matrix(ielem, local_mass, mass.vals);
    }
    // rhs = Mass * f
    std::vector<double> fvec = fem_.zero_vector();
    for (size_t ibas = 0; ibas < fem_.n_bases(); ++ibas) {
        Point p = fem_.reference_point(ibas);
        fvec[ibas] = test_data_->f(p);
    }
    std::vector<double> ret = mass.mult_vec(fvec);

    // Neumann bc
    for (size_t iface: neumann_faces()) {
        auto [ielem, elem] = fem_.boundary_element(iface);
        std::vector<double> local_neu = face_neumann_vector(elem);
        fem_.add_to_global_vector(ielem, local_neu, ret, -1.0);
    }

    // Robin boundary vector
    for (size_t iface: robin_faces()) {
        auto [ielem, elem] = fem_.boundary_element(iface);
        fem_.add_to_global_vector(ielem, face_robin_vector(elem), ret, -1.0);
    }

    // Dirichlet bc
    for (size_t iface: dirichlet_faces()) {
        auto [ielem, elem] = fem_.boundary_element(iface);
        for (size_t ibas: fem_.tab_elem_basis(ielem)) {
            Point p = fem_.reference_point(ibas);
            ret[ibas] = test_data_->exact_solution(p);
        }
    }

    return ret;
}

double BaseProblem::compute_norm2() const {
    double integral = 0.0;
    double full_area = 0.0;

    for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
        auto [ielem, elem] = fem_.internal_element(icell);

        auto fun = [&](Point p) -> std::vector<double> {
            auto val = FemElementValue(&elem, p);

            auto local_u = fem_.local_vector(ielem, u_);
            double uh = val.interpolate(local_u);

            Point p_phys = elem.geometry->to_physical(p);
            double diff = uh - test_data_->exact_solution(p_phys);
            double modj = val.modj();

            return {diff * diff * modj, modj};
        };

        // compute integral( (u - u_ex)^2 ) in cell
        auto local = elem.quadrature->integrate(fun);
        integral += local[0];
        full_area += local[1];
    }

    return std::sqrt(integral / full_area);
}

std::vector<double> BaseProblem::element_mass_matrix(const FemElement& el) const {
    auto fun = [&el](Point p) -> std::vector<double> {
        const size_t n = el.shape->size();
        std::vector<double> ret(n * n, 0.0);
        auto val = FemElementValue(&el, p);

        for (size_t ishape = 0; ishape < n; ++ishape) {
            for (size_t jshape = 0; jshape <= ishape; ++jshape) {
                const size_t k1 = ishape * n + jshape;
                ret[k1] = val.shape_value(ishape) * val.shape_value(jshape) * val.modj();
                if (ishape != jshape) {
                    const size_t k2 = jshape * n + ishape;
                    ret[k2] = ret[k1];
                }
            }
        }

        return ret;
    };

    return el.quadrature->integrate(fun);
}

std::vector<double> BaseProblem::element_stiffness_matrix(const FemElement& el) const {
    auto fun = [&el](Point p) -> std::vector<double> {
        const size_t n = el.shape->size();
        std::vector<double> ret(n * n, 0.0);
        auto val = FemElementValue(&el, p);

        for (size_t ishape = 0; ishape < n; ++ishape) {
            for (size_t jshape = 0; jshape <= ishape; ++jshape) {
                const size_t k1 = ishape * n + jshape;
                Vector g1 = val.shape_physical_gradient(ishape);
                Vector g2 = val.shape_physical_gradient(jshape);
                ret[k1] = dot_product(g1, g2) * val.modj();
                if (ishape != jshape) {
                    const size_t k2 = jshape * n + ishape;
                    ret[k2] = ret[k1];
                }
            }
        }

        return ret;
    };

    return el.quadrature->integrate(fun);
}

std::vector<double> BaseProblem::face_neumann_vector(const FemElement& el) const {
    auto fun = [&](Point p) -> std::vector<double> {
        const size_t n = el.shape->size();
        std::vector<double> ret(n, 0.0);
        auto val = FemElementValue(&el, p);
        Point p_phys = el.geometry->to_physical(p);
        double neu_value = -test_data_->dudn(p_phys);

        for (size_t ishape = 0; ishape < n; ++ishape) {
            ret[ishape] = neu_value * val.shape_value(ishape) * val.modj();
        }

        return ret;
    };

    return el.quadrature->integrate(fun);
};

std::vector<double> BaseProblem::element_robin_matrix(const FemElement& el) const {
    auto fun = [this, &el](Point p) -> std::vector<double> { 
        const size_t n = el.shape->size();
        std::vector<double> ret(n * n, 0.0);
        auto val = FemElementValue(&el, p);
        Point p_phys = el.geometry->to_physical(p);
        double alpha = test_data_->dudn_alpha(p_phys);
        double jac = val.modj(); 
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < n; ++j) {
                ret[i * n + j] = alpha * val.shape_value(i) * val.shape_value(j) * jac;
            }
        }
        return ret;
    };
    return el.quadrature->integrate(fun);
    
}

std::vector<double> BaseProblem::face_robin_vector(const FemElement& el) const {
    auto fun = [&](Point p) -> std::vector<double> {
        const size_t n = el.shape->size();
        std::vector<double> ret(n, 0.0);
        auto val = FemElementValue(&el, p);
        Point p_phys = el.geometry->to_physical(p);
        double beta = test_data_->dudn_beta(p_phys);
        double jac = val.modj(); 
        for (size_t i = 0; i < n; ++i) {
            ret[i] = beta * val.shape_value(i) * jac;
        }
        return ret;
    };
    return el.quadrature->integrate(fun);
}


////////////////////////////////////////////////////////////////////////////////
// Poisson1D_Linear
////////////////////////////////////////////////////////////////////////////////
class Poisson1D_Linear : public BaseProblem {
public:
    virtual ~Poisson1D_Linear() = default;
    Poisson1D_Linear(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data, int gauss_poly = 2)
        : BaseProblem(grid, test_data, build_fem(grid, gauss_poly)) {}

private:
    static FemAssembler build_fem(std::shared_ptr<IGrid> grid, int gauss_poly);
};

FemAssembler Poisson1D_Linear::build_fem(std::shared_ptr<IGrid> grid, int gauss_poly) {
    // basis count in case of linear elements = number of cell points
    size_t n_bases = grid->n_points();
    // finite elements vector
    std::vector<FemElement> elements;
    // local-to-global basis mapping
    std::vector<std::vector<size_t>> shape_to_basis;

    // set quadrature
    std::shared_ptr<const Quadrature> quad = quadrature_segment_gauss(gauss_poly);
    // canonic shape functions are the same for all linear segment elements
    auto shape = std::make_shared<SegmentLinearShape>();
    // assemble internal elements
    for (size_t icell = 0; icell < grid->n_cells(); ++icell) {
        std::vector<size_t> ipoints = grid->tab_cell_point(icell);
        Point p0 = grid->point(ipoints[0]);
        Point p1 = grid->point(ipoints[1]);

        // build geometry
        auto geom = std::make_shared<SegmentLinearGeometry>(p0, p1);
        // build element
        elements.push_back(FemElement{.geometry = geom, .shape = shape, .quadrature = quad});
        // add entry to local-to-global mapping
        shape_to_basis.push_back(std::move(ipoints));
    }
    // build assembler for internal volume elements
    FemAssembler assem(n_bases, std::move(elements), std::move(shape_to_basis));

    // assemble boundary elements
    for (size_t iface: grid->boundary_faces()) {
        assem.add_boundary_element(iface, *grid, quadrature_point());
    }

    return assem;
}

///////////////////////////////////////////////////////////////////////////////
// Poisson1D_Linear_Dirichlet
///////////////////////////////////////////////////////////////////////////////
class Poisson1D_Linear_Dirichlet : public Poisson1D_Linear {
public:
    Poisson1D_Linear_Dirichlet(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data)
        : Poisson1D_Linear(grid, test_data) {}

private:
    std::vector<size_t> dirichlet_faces() const override {
        return grid_->boundary_faces();
    }
};

///////////////////////////////////////////////////////////////////////////////
// Poisson1D_Linear_Neumann_Dirichlet
///////////////////////////////////////////////////////////////////////////////
class Poisson1D_Linear_Neumann_Dirichlet : public Poisson1D_Linear {
public:
    Poisson1D_Linear_Neumann_Dirichlet(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data)
        : Poisson1D_Linear(grid, test_data) {}

private:
    std::vector<size_t> dirichlet_faces() const override {
        std::vector<size_t> ret;
        for (size_t iface: grid_->boundary_faces()) {
            double x = grid_->face_center(iface).x;
            if (std::abs(x) < 1e-8) {
                ret.push_back(iface);
            }
        }
        return ret;
    }
    std::vector<size_t> neumann_faces() const override {
        std::vector<size_t> ret;
        for (size_t iface: grid_->boundary_faces()) {
            double x = grid_->face_center(iface).x;
            if (std::abs(x - 1) < 1e-8) {
                ret.push_back(iface);
            }
        }
        return ret;
    }
};

class TestProblem1D : public ITestData {
public:
    double exact_solution(Point p) const override {
        double x = p.x;
        return std::sin(10.0 * x * x);
    }

    double f(Point p) const override {
        double x = p.x;
        return 400.0 * x * x * std::sin(10.0 * x * x) - 20.0 * std::cos(10.0 * x * x);
    }

    double dudn(Point p) const override {
        double x = p.x;
        double du = std::cos(10.0 * x * x) * 20.0 * x;
        return (std::abs(x) < 1e-8) ? -du : du;
    }

    double dudn_alpha(Point) const override {
        _THROW_NOT_IMP_;
    }

    double dudn_beta(Point) const override {
        _THROW_NOT_IMP_;
    }
};


class HomeworkData1D : public ITestData {
public:
    double exact_solution(Point p) const override {
        return 2.0 + p.x + std::sin(8.0 * p.x * p.x + 1.0);
    }
    double f(Point p) const override {
        const double x = p.x, a = 8.0*x*x + 1.0;
        return 256.0*x*x*std::sin(a) - 16.0*std::cos(a);
    }
    double dudn(Point p) const override {
        const double x = p.x;
        const double du = 1.0 + 16.0*x*std::cos(8.0*x*x+1.0);
        return x < 0.5 ? -du : du;
    }
    double dudn_alpha(Point) const override { return 1.0; }
    double dudn_beta(Point p) const override {
        return -dudn(p) - dudn_alpha(p)*exact_solution(p);
    }
};

class Homework1D : public Poisson1D_Linear {
public:
    Homework1D(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> data,
               int gauss_poly = 2, bool robin = false)
        : Poisson1D_Linear(grid, data, gauss_poly), robin_(robin) {}

    // Independent error integration with the same high-order quadrature for every run.
    double reference_norm() const {
        double integral = 0.0, area = 0.0;
        auto quad = quadrature_segment_gauss(6);
        for (size_t icell=0; icell<grid_->n_cells(); ++icell) {
            auto [ielem, elem] = fem_.internal_element(icell);
            const auto local_u = fem_.local_vector(ielem, u_);
            auto fun = [&](Point p) -> std::vector<double> {
                FemElementValue val(&elem,p);
                double diff=val.interpolate(local_u)-test_data_->exact_solution(elem.geometry->to_physical(p));
                return {diff*diff*val.modj(),val.modj()};
            };
            const auto local=quad->integrate(fun);
            integral+=local[0];
            area+=local[1];
        }
        return std::sqrt(integral/area);
    }
private:
    bool robin_;
    std::vector<size_t> dirichlet_faces() const override {
        std::vector<size_t> ret;
        if (!robin_) for (size_t iface:grid_->boundary_faces())
            if (std::abs(grid_->face_center(iface).x-1.0)<1e-8) ret.push_back(iface);
        return ret;
    }
    std::vector<size_t> neumann_faces() const override {
        std::vector<size_t> ret;
        if (!robin_) for (size_t iface:grid_->boundary_faces())
            if (std::abs(grid_->face_center(iface).x)<1e-8) ret.push_back(iface);
        return ret;
    }
    std::vector<size_t> robin_faces() const override {
        return robin_ ? grid_->boundary_faces() : std::vector<size_t>{};
    }
};

class HomeworkData2D : public ITestData {
public:
    double exact_solution(Point p) const override {
        return 3.0+p.x+0.5*p.y+std::sin(6.0*p.x*p.x+4.0*p.y*p.y+1.0);
    }
    double f(Point p) const override {
        const double x=p.x,y=p.y,a=6.0*x*x+4.0*y*y+1.0;
        return (144.0*x*x+64.0*y*y)*std::sin(a)-20.0*std::cos(a);
    }
    double dudn(Point p) const override {
        const double a=6.0*p.x*p.x+4.0*p.y*p.y+1.0;
        const double ux=1.0+12.0*p.x*std::cos(a),uy=0.5+8.0*p.y*std::cos(a);
        if (std::abs(p.y)<1e-8) return -uy;
        if (std::abs(p.y-1.0)<1e-8) return uy;
        return p.x < 0.5 ? -ux : ux;
    }
    double dudn_alpha(Point) const override {return 4.0;}
    double dudn_beta(Point p) const override {
        return -dudn(p)-dudn_alpha(p)*exact_solution(p);
    }
};

class Problem2D_Linear : public BaseProblem {
public:
    Problem2D_Linear(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data)
        : BaseProblem(grid, test_data, build_fem(grid)) {}

protected:
    std::vector<size_t> dirichlet_faces() const override {
        std::vector<size_t> ret;
        for (size_t iface: grid_->boundary_faces()) {
            Point p = grid_->face_center(iface);
            if (std::abs(p.x) < 1e-8 || std::abs(p.x - 1.0) < 1e-8) {
                ret.push_back(iface);
            }
        }
        return ret;
    }

    std::vector<size_t> neumann_faces() const override {
        std::vector<size_t> ret;
        for (size_t iface: grid_->boundary_faces()) {
            Point p = grid_->face_center(iface);
            if (std::abs(p.y) < 1e-8) {
                ret.push_back(iface);
            }
        }
        return ret;
    }

    std::vector<size_t> robin_faces() const override{
        std::vector<size_t> ret;
        for (size_t iface: grid_->boundary_faces()) {
            Point p = grid_->face_center(iface);
            if (std::abs(p.y - 1.0) < 1e-8) {
                ret.push_back(iface);
            }
        }
        return ret;
    }

private:
    static FemAssembler build_fem(std::shared_ptr<IGrid> grid) {
        size_t n_bases = grid->n_points();
        std::vector<FemElement> elements;
        std::vector<std::vector<size_t>> shape_to_basis;

        auto shape_tri = std::make_shared<TriangleLinearShape>();
        auto shape_sqr = std::make_shared<QuadrangleLinearShape>();
        std::shared_ptr<const Quadrature> quad_tri = quadrature_triangle_gauss(2);
        std::shared_ptr<const Quadrature> quad_sqr = quadrature_square_gauss(2);

        for (size_t icell = 0; icell < grid->n_cells(); ++icell) {
            std::vector<size_t> ipoints = grid->tab_cell_point(icell);
            Point p0 = grid->point(ipoints[0]);
            Point p1 = grid->point(ipoints[1]);
            Point p2 = grid->point(ipoints[2]);
            if (ipoints.size() == 3) {
                auto geom = std::make_shared<TriangleLinearGeometry>(p0, p1, p2);
                elements.push_back(FemElement{.geometry = geom, .shape = shape_tri, .quadrature = quad_tri});
            } else if (ipoints.size() == 4) {
                Point p3 = grid->point(ipoints[3]);
                auto geom = std::make_shared<QuadrangleLinearGeometry>(p0, p1, p2, p3);
                elements.push_back(FemElement{.geometry = geom, .shape = shape_sqr, .quadrature = quad_sqr});
            } else {
                _THROW_NOT_IMP_;
            }
            shape_to_basis.push_back(std::move(ipoints));
        }

        FemAssembler assem(n_bases, std::move(elements), std::move(shape_to_basis));

        std::shared_ptr<const Quadrature> quad_face = quadrature_segment_gauss(2);
        for (size_t iface: grid->boundary_faces()) {
            assem.add_boundary_element(iface, *grid, quad_face);
        }
        return assem;
    }
};

const std::array<size_t,8> homework_levels={10,20,40,80,160,320,640,1000};

void run_fem_1d(bool robin) {
    auto data=std::make_shared<HomeworkData1D>();
    std::ofstream csv(robin?"fem1d_robin.csv":"fem1d_gauss.csv");
    REQUIRE(csv.is_open());
    csv<<"n,gauss_poly,L2,L2_reference\n"<<std::setprecision(16);
    for (int gp : {1,2,3}) {
        if (robin && gp!=2) continue;
        double prev_error=0.0;
        size_t prev_n=0;
        for (size_t n:homework_levels) {
            auto grid=std::make_shared<Grid1D>(0,1,n);
            Homework1D worker(grid,data,gp,robin);
            const double err=worker.solve(), ref=worker.reference_norm();
            CAPTURE(n,gp,robin);
            CHECK(std::isfinite(err)); CHECK(std::isfinite(ref)); CHECK(ref>0.0);
            if (n==1000) {
                double order=std::log(prev_error/ref)/std::log(static_cast<double>(n)/static_cast<double>(prev_n));
                CHECK(order>1.8); CHECK(order<2.2);
            }
            prev_error=ref;prev_n=n;
            csv<<n<<','<<gp<<','<<err<<','<<ref<<std::endl;
            std::cout<<"n="<<n<<" gauss="<<gp<<" L2="<<std::setprecision(16)<<err<<" reference="<<ref<<std::endl;
            worker.save_vtk(std::string(robin?"fem1d_robin":"fem1d_gauss_"+std::to_string(gp))+"_n="+std::to_string(n)+".vtk");
        }
    }
}

} // namespace

TEST_CASE("Poisson-fem 1D solver, linear segment elements", "[poisson1-fem-linear-dir]") {
    std::cout << std::endl << "--- [poisson1-fem-linear-dir] --- " << std::endl;
    auto grid = std::make_shared<Grid1D>(0, 1, 10);
    auto test_data = std::make_shared<TestProblem1D>();
    Poisson1D_Linear_Dirichlet worker(grid, test_data);
    double nrm = worker.solve();
    worker.save_vtk("poisson1_fem.vtk");
    std::cout << grid->n_cells() << " " << nrm << std::endl;
    CHECK(nrm == Approx(0.1969396123).margin(1e-6));
}

TEST_CASE("Poisson-fem 1D solver, linear segment elements", "[poisson1-fem-linear-neu-dir]") {
    std::cout << std::endl << "--- [poisson1-fem-linear-neu-dir] --- " << std::endl;
    auto grid = std::make_shared<Grid1D>(0, 1, 10);
    auto test_data = std::make_shared<TestProblem1D>();
    Poisson1D_Linear_Neumann_Dirichlet worker(grid, test_data);
    double nrm = worker.solve();
    worker.save_vtk("poisson1_fem.vtk");
    std::cout << grid->n_cells() << " " << nrm << std::endl;
    CHECK(nrm == Approx(3.9046396155).margin(1e-6));
}

TEST_CASE("Homework 3.5 point 1: Gauss quadrature convergence","[fem35-point1]") {
    run_fem_1d(false);
}

TEST_CASE("Homework 3.5 point 2: Robin boundaries","[fem35-point2]") {
    HomeworkData1D data;
    CHECK(std::abs(data.dudn_beta(Point{0,0,0}))>1e-8);
    CHECK(std::abs(data.dudn_beta(Point{1,0,0}))>1e-8);
    run_fem_1d(true);
}

TEST_CASE("Homework 3.5 point 3: mixed boundaries on unstructured grids","[fem35-point3]") {
    auto data=std::make_shared<HomeworkData2D>();
    std::ofstream csv("fem2d_mixed.csv");
    REQUIRE(csv.is_open());
    csv<<"n,target_cells,actual_cells,n_points,L2\n"<<std::setprecision(16);
    for (size_t n:homework_levels) {
        const size_t target=n*n;
        auto grid=UnstructuredGrid2D::vtk_read_p(test_directory_file("tetragrid_"+std::to_string(target)+".vtk"));
        Problem2D_Linear worker(grid,data);
        double err=worker.solve();
        CAPTURE(n,target);
        CHECK(std::isfinite(err)); CHECK(err>0.0);
        csv<<n<<','<<target<<','<<grid->n_cells()<<','<<grid->n_points()<<','<<err<<std::endl;
        std::cout<<"n="<<n<<" cells="<<grid->n_cells()<<" L2="<<std::setprecision(16)<<err<<std::endl;
        worker.save_vtk("fem2d_mixed_n="+std::to_string(n)+".vtk");
    }
}

