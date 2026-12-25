#include "cfd/debug/printer.hpp"
#include "cfd/debug/saver.hpp"
#include "cfd/fem/elem1d/segment_cubic.hpp"
#include "cfd/fem/elem1d/segment_linear.hpp"
#include "cfd/fem/elem1d/segment_quadratic.hpp"
#include "cfd/fem/elem2d/quadrangle_linear.hpp"
#include "cfd/fem/elem2d/quadrangle_quadratic.hpp"
#include "cfd/fem/elem2d/triangle_linear.hpp"
#include "cfd/fem/elem2d/triangle_quadratic.hpp"
#include "cfd/fem/fem_assembler.hpp"
#include "cfd/fem/fem_sorted_cell_info.hpp"
#include "cfd/grid/grid1d.hpp"
#include "cfd/grid/regular_grid2d.hpp"
#include "cfd/grid/unstructured_grid2d.hpp"
#include "cfd/grid/vtk.hpp"
#include "cfd/mat/csrmat.hpp"
#include "cfd/mat/sparse_matrix_solver.hpp"
#include "cfd/mat/umfpack_solver.hpp"
#include "cfd/numeric_integration/numeric_integration.hpp"
#include "cfd27_test.hpp"
#include "test/utils/filesystem.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <array>
#include <cmath>
#include <stdexcept>

using namespace cfd;

namespace {

class ITestData {
public:
    virtual ~ITestData() = default;
    virtual double exact_solution(Point p) const = 0;
    virtual Vector exact_grad(Point p) const = 0;
    virtual double f(Point p) const = 0;
};

class BaseProblem {
public:
    virtual ~BaseProblem() = default;

    BaseProblem(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data, FemAssembler fem);

    double solve();

    [[maybe_unused]] void save_vtk(const std::string& filename) const;

protected:
    virtual std::vector<size_t> dirichlet_faces() const {
        return {};
    }
    virtual std::vector<size_t> neumann_faces() const {
        return {};
    }

    std::shared_ptr<IGrid> grid_;
    std::shared_ptr<ITestData> test_data_;
    FemAssembler fem_;
    std::vector<double> u_;

    std::vector<double> element_mass_matrix(const FemElement& el) const;
    std::vector<double> element_stiffness_matrix(const FemElement& el) const;
    std::vector<double> face_neumann_vector(size_t iface, const FemElement& el) const;

    virtual CsrMatrix approximate_lhs() const;
    virtual std::vector<double> approximate_rhs() const;
    double compute_norm2() const;
};

BaseProblem::BaseProblem(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data, FemAssembler fem)
    : grid_(grid),
      test_data_(test_data),
      fem_(std::move(fem)) {}

double BaseProblem::solve() {
    // 1. build SLAE
    CsrMatrix mat = approximate_lhs();
    std::vector<double> rhs = approximate_rhs();
    // 2. solve SLAE
    UmfpackSolver solver;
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
        fvec[ibas] = test_data_->f(p); // f_vec_i = f(x_i)
    }
    std::vector<double> ret = mass.mult_vec(fvec); // M · fvec

    // Neumann bc
    for (size_t iface: neumann_faces()) {
        auto [ielem, elem] = fem_.boundary_element(iface);
        std::vector<double> local_neu = face_neumann_vector(iface, elem);
        fem_.add_to_global_vector(ielem, local_neu, ret, -1.0);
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
        const auto local_u = fem_.local_vector(ielem, u_);

        auto fun = [&](Point p) -> std::vector<double> {
            auto val = FemElementValue(&elem, p);

            double uh = val.interpolate(local_u);

            Point p_phys = elem.geometry->to_physical(p);
            double diff = uh - test_data_->exact_solution(p_phys);
            double modj = val.modj();

            return {diff * diff * modj, modj};
        };

        std::shared_ptr<const Quadrature> quadrature;
        switch (grid_->tab_cell_point(icell).size()) {
        case 2:
            quadrature = quadrature_segment_gauss(5);
            break;
        case 3:
            quadrature = quadrature_triangle_gauss(5);
            break;
        case 4:
            quadrature = quadrature_square_gauss(5);
            break;
        default:
            _THROW_NOT_IMP_;
        }

        // compute integral( (u - u_ex)^2 ) in cell
        auto local = quadrature->integrate(fun);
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

std::vector<double> BaseProblem::face_neumann_vector(size_t iface, const FemElement& el) const {
    Vector outer_phys_normal = grid_->face_normal(iface);
    if (grid_->tab_face_cell(iface)[0] == INVALID_INDEX) {
        outer_phys_normal *= -1;
    }

    auto fun = [&](Point p) -> std::vector<double> {
        const size_t n = el.shape->size();
        std::vector<double> ret(n, 0.0);
        auto val = FemElementValue(&el, p);
        Point p_phys = el.geometry->to_physical(p);
        double neu_value = -dot_product(test_data_->exact_grad(p_phys), outer_phys_normal);

        for (size_t ishape = 0; ishape < n; ++ishape) {
            ret[ishape] = neu_value * val.shape_value(ishape) * val.modj();
        }

        return ret;
    };

    return el.quadrature->integrate(fun);
};

////////////////////////////////////////////////////////////////////////////////
// Poisson1D
////////////////////////////////////////////////////////////////////////////////
class Poisson1D : public BaseProblem {
public:
    virtual ~Poisson1D() = default;
    Poisson1D(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data, FemAssembler fem)
        : BaseProblem(grid, test_data, std::move(fem)) {}


    size_t n_bases() const { return fem_.n_bases(); }
    // Sample the actual polynomial FEM solution on every segment.
    void save_profile_vtk(const std::string& filename, size_t subdivisions = 8) const {
        if (grid_->n_cells() == 0 || subdivisions == 0 || u_.size() != fem_.n_bases()) {
            throw std::runtime_error("Invalid FEM profile");
        }
        std::vector<Point> points;
        std::vector<double> numerical, exact;
        const size_t npts = grid_->n_cells() * subdivisions + 1;
        points.reserve(npts);
        numerical.reserve(npts);
        exact.reserve(npts);
        for (size_t icell = 0; icell < grid_->n_cells(); ++icell) {
            auto [ielem, elem] = fem_.internal_element(icell);
            const auto local = fem_.local_vector(ielem, u_);
            for (size_t i = 0; i <= subdivisions; ++i) {
                if (icell > 0 && i == 0) continue;
                const Point xi{-1.0 + 2.0 * double(i) / double(subdivisions)};
                const Point p = elem.geometry->to_physical(xi);
                const FemElementValue val(&elem, xi);
                points.push_back(p);
                numerical.push_back(val.interpolate(local));
                exact.push_back(test_data_->exact_solution(p));
            }
        }
        std::ofstream out(filename);
        if (!out) throw std::runtime_error("Cannot write profile VTK");
        out << std::setprecision(17)
            << "# vtk DataFile Version 3.0\nFEM sampled profile\nASCII\nDATASET POLYDATA\nPOINTS "
            << points.size() << " double\n";
        for (Point p: points) out << p.x << ' ' << p.y << ' ' << p.z << '\n';
        out << "LINES 1 " << points.size() + 1 << '\n' << points.size();
        for (size_t i = 0; i < points.size(); ++i) out << ' ' << i;
        out << "\nPOINT_DATA " << points.size() << '\n';
        out << "SCALARS numerical double 1\nLOOKUP_TABLE default\n";
        for (double v: numerical) out << v << '\n';
        out << "SCALARS exact double 1\nLOOKUP_TABLE default\n";
        for (double v: exact) out << v << '\n';
        out << "SCALARS absolute_error double 1\nLOOKUP_TABLE default\n";
        for (size_t i = 0; i < points.size(); ++i) out << std::abs(numerical[i] - exact[i]) << '\n';
        if (!out) throw std::runtime_error("Cannot finish profile VTK");
    }

protected:
    static FemAssembler build_segment_fem(std::shared_ptr<IGrid> grid, std::shared_ptr<const IElementShape> shape,
                                          size_t n_inner, int gauss_poly);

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

FemAssembler Poisson1D::build_segment_fem(std::shared_ptr<IGrid> grid, std::shared_ptr<const IElementShape> shape,
                                          size_t n_inner, int gauss_poly) {
    const size_t n_points = grid->n_points();
    // basis count = vertex bases + n_inner bases in each cell
    const size_t n_bases = n_points + n_inner * grid->n_cells();
    // finite elements vector
    std::vector<FemElement> elements;
    // local-to-global basis mapping
    std::vector<std::vector<size_t>> shape_to_basis;
    elements.reserve(grid->n_cells());
    shape_to_basis.reserve(grid->n_cells());

    // set quadrature
    std::shared_ptr<const Quadrature> quad = quadrature_segment_gauss(gauss_poly);
    // assemble internal elements
    for (size_t icell = 0; icell < grid->n_cells(); ++icell) {
        std::vector<size_t> ipoints = grid->tab_cell_point(icell);
        Point p0 = grid->point(ipoints[0]);
        Point p1 = grid->point(ipoints[1]);

        // build geometry (linear for all orders)
        auto geom = std::make_shared<SegmentLinearGeometry>(p0, p1);
        // build element
        elements.push_back(FemElement{.geometry = geom, .shape = shape, .quadrature = quad});
        // add inner (non-vertex) bases of this cell to local-to-global mapping
        for (size_t k = 0; k < n_inner; ++k) {
            ipoints.push_back(n_points + n_inner * icell + k);
        }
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

////////////////////////////////////////////////////////////////////////////////
// Poisson1D_Linear / Quadratic / Cubic
////////////////////////////////////////////////////////////////////////////////
class Poisson1D_Linear : public Poisson1D {
public:
    Poisson1D_Linear(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data, int gauss_poly = 3)
        : Poisson1D(grid, test_data, build_segment_fem(grid, std::make_shared<SegmentLinearShape>(), 0, gauss_poly)) {}
};

class Poisson1D_Quadratic : public Poisson1D {
public:
    Poisson1D_Quadratic(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data, int gauss_poly = 3)
        : Poisson1D(grid, test_data,
                    build_segment_fem(grid, std::make_shared<SegmentQuadraticShape>(), 1, gauss_poly)) {}
};

class Poisson1D_Cubic : public Poisson1D {
public:
    Poisson1D_Cubic(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data, int gauss_poly = 5)
        : Poisson1D(grid, test_data, build_segment_fem(grid, std::make_shared<SegmentCubicShape>(), 2, gauss_poly)) {}
};

////////////////////////////////////////////////////////////////////////////////
// Poisson2D
////////////////////////////////////////////////////////////////////////////////
class Poisson2D : public BaseProblem {
public:
    virtual ~Poisson2D() = default;
    Poisson2D(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data, FemAssembler fem)
        : BaseProblem(grid, test_data, std::move(fem)) {}


    size_t n_bases() const { return fem_.n_bases(); }
    // Write all DOFs, including edge and center nodes of quadratic elements.
    void save_high_order_vtk(const std::string& filename) const {
        if (u_.size() != fem_.n_bases()) throw std::runtime_error("No FEM solution");
        std::ofstream out(filename);
        if (!out) throw std::runtime_error("Cannot write FEM VTK");
        const size_t np = fem_.n_bases(), nc = grid_->n_cells();
        out << std::setprecision(17)
            << "# vtk DataFile Version 3.0\nHigh order FEM\nASCII\nDATASET UNSTRUCTURED_GRID\nPOINTS "
            << np << " double\n";
        for (size_t i = 0; i < np; ++i) {
            Point p = fem_.reference_point(i);
            out << p.x << ' ' << p.y << ' ' << p.z << '\n';
        }
        size_t total = 0;
        std::vector<int> types;
        types.reserve(nc);
        for (size_t ic = 0; ic < nc; ++ic) {
            const auto ielem = fem_.internal_element(ic).index;
            const size_t m = fem_.tab_elem_basis(ielem).size();
            total += 1 + m;
            if (m == 3) types.push_back(5);       // VTK_TRIANGLE
            else if (m == 4) types.push_back(9); // VTK_QUAD
            else if (m == 6) types.push_back(22);// VTK_QUADRATIC_TRIANGLE
            else if (m == 9) types.push_back(28);// VTK_BIQUADRATIC_QUAD
            else throw std::runtime_error("Unsupported VTK FEM element");
        }
        out << "CELLS " << nc << ' ' << total << '\n';
        for (size_t ic = 0; ic < nc; ++ic) {
            const auto ielem = fem_.internal_element(ic).index;
            const auto& bas = fem_.tab_elem_basis(ielem);
            out << bas.size();
            for (size_t i: bas) out << ' ' << i;
            out << '\n';
        }
        out << "CELL_TYPES " << nc << '\n';
        for (int t: types) out << t << '\n';
        out << "POINT_DATA " << np << "\nSCALARS numerical double 1\nLOOKUP_TABLE default\n";
        for (double v: u_) out << v << '\n';
        out << "SCALARS exact double 1\nLOOKUP_TABLE default\n";
        for (size_t i = 0; i < np; ++i) out << test_data_->exact_solution(fem_.reference_point(i)) << '\n';
        out << "SCALARS absolute_error double 1\nLOOKUP_TABLE default\n";
        for (size_t i = 0; i < np; ++i) {
            out << std::abs(u_[i] - test_data_->exact_solution(fem_.reference_point(i))) << '\n';
        }
        if (!out) throw std::runtime_error("Cannot finish FEM VTK");
    }

protected:
    static FemAssembler build_fem2d(std::shared_ptr<IGrid> grid, std::shared_ptr<const IElementShape> shape_tri,
                                    std::shared_ptr<const IElementShape> shape_sqr, bool is_quadratic, int gauss_poly);

private:
    std::vector<size_t> dirichlet_faces() const override {
        // return grid_->boundary_faces();
        std::vector<size_t> ret;
        for (size_t iface: grid_->boundary_faces()) {
            Point p = grid_->face_center(iface);
            if (std::abs(p.x) < 1e-8 || std::abs(p.y) < 1e-8) {
                ret.push_back(iface);
            }
        }
        return ret;
    }
    std::vector<size_t> neumann_faces() const override {
        // return {};
        std::vector<size_t> ret;
        for (size_t iface: grid_->boundary_faces()) {
            Point p = grid_->face_center(iface);
            if (std::abs(p.x - 1) < 1e-8 || std::abs(p.y - 1) < 1e-8) {
                ret.push_back(iface);
            }
        }
        return ret;
    }
};

FemAssembler Poisson2D::build_fem2d(std::shared_ptr<IGrid> grid, std::shared_ptr<const IElementShape> shape_tri,
                                    std::shared_ptr<const IElementShape> shape_sqr, bool is_quadratic, int gauss_poly) {
    const size_t n_points = grid->n_points();

    // count additional bases (only for quadratic elements)
    size_t n_quadrangles = 0;
    if (is_quadratic) {
        for (size_t icell = 0; icell < grid->n_cells(); ++icell) {
            if (grid->tab_cell_point(icell).size() == 4) {
                ++n_quadrangles;
            }
        }
    }
    const size_t n_edge_bases = is_quadratic ? grid->n_faces() : 0;
    const size_t n_bases = n_points + n_edge_bases + n_quadrangles;
    size_t next_center_basis = n_points + n_edge_bases;

    // finite elements vector
    std::vector<FemElement> elements;
    // local-to-global basis mapping
    std::vector<std::vector<size_t>> shape_to_basis;
    elements.reserve(grid->n_cells());
    shape_to_basis.reserve(grid->n_cells());

    // set quadratures
    std::shared_ptr<const Quadrature> quad_tri = quadrature_triangle_gauss(gauss_poly);
    std::shared_ptr<const Quadrature> quad_sqr = quadrature_square_gauss(gauss_poly);

    // assemble internal elements
    for (size_t icell = 0; icell < grid->n_cells(); ++icell) {
        std::vector<size_t> ipoints = grid->tab_cell_point(icell);
        const size_t n_vert = ipoints.size();
        Point p0 = grid->point(ipoints[0]);
        Point p1 = grid->point(ipoints[1]);
        Point p2 = grid->point(ipoints[2]);

        if (n_vert == 3) {
            auto geom = std::make_shared<TriangleLinearGeometry>(p0, p1, p2);
            elements.push_back(FemElement{.geometry = geom, .shape = shape_tri, .quadrature = quad_tri});
        } else if (n_vert == 4) {
            Point p3 = grid->point(ipoints[3]);
            auto geom = std::make_shared<QuadrangleLinearGeometry>(p0, p1, p2, p3);
            elements.push_back(FemElement{.geometry = geom, .shape = shape_sqr, .quadrature = quad_sqr});
        } else {
            _THROW_NOT_IMP_;
        }

        if (is_quadratic) {
            const PolygonElementInfo info(*grid, icell);
            for (size_t iface: info.ifaces) ipoints.push_back(n_points + iface);
            // basis in the quadrangle center
            if (n_vert == 4) {
                ipoints.push_back(next_center_basis++);
            }
        }
        shape_to_basis.push_back(std::move(ipoints));
    }
    // build assembler for internal volume elements
    FemAssembler assem(n_bases, std::move(elements), std::move(shape_to_basis));

    // assemble boundary elements
    std::shared_ptr<const Quadrature> quad_bnd = quadrature_segment_gauss(gauss_poly);
    for (size_t iface: grid->boundary_faces()) {
        assem.add_boundary_element(iface, *grid, quad_bnd);
    }

    return assem;
}

////////////////////////////////////////////////////////////////////////////////
// Poisson2D_Linear / Quadratic
////////////////////////////////////////////////////////////////////////////////
class Poisson2D_Linear : public Poisson2D {
public:
    Poisson2D_Linear(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data, int gauss_poly = 3)
        : Poisson2D(grid, test_data,
                    build_fem2d(grid, std::make_shared<TriangleLinearShape>(),
                                std::make_shared<QuadrangleLinearShape>(), false, gauss_poly)) {}
};

class Poisson2D_Quadratic : public Poisson2D {
public:
    Poisson2D_Quadratic(std::shared_ptr<IGrid> grid, std::shared_ptr<ITestData> test_data, int gauss_poly = 5)
        : Poisson2D(grid, test_data,
                    build_fem2d(grid, std::make_shared<TriangleQuadraticShape>(),
                                std::make_shared<QuadrangleQuadraticShape>(), true, gauss_poly)) {}
};

////////////////////////////////////////////////////////////////////////////////////
// TestProblem1D
////////////////////////////////////////////////////////////////////////////////////
class TestProblem1D : public ITestData {
public:
    double exact_solution(Point p) const override {
        double x = p.x;
        return std::sin(10.0 * x * x);
    }

    Vector exact_grad(Point p) const override {
        double x = p.x;
        return {std::cos(10.0 * x * x) * 20.0 * x, 0, 0};
    }

    double f(Point p) const override {
        double x = p.x;
        return 400.0 * x * x * std::sin(10.0 * x * x) - 20.0 * std::cos(10.0 * x * x);
    }
};

////////////////////////////////////////////////////////////////////////////////////
// TestProblem2D
////////////////////////////////////////////////////////////////////////////////////
class TestProblem2D : public ITestData {
    static constexpr double a = 0.03;

public:
    double exact_solution(Point p) const override {
        const double x = p.x + a;
        const double y = p.y + a;
        const double rho = std::sqrt(x * x + y * y);
        const double L = std::log(rho);
        return std::sin(3.0 * L * L + 9.0 * rho);
    }

    Vector exact_grad(Point p) const override {
        const double x = p.x + a;
        const double y = p.y + a;
        const double rho = std::sqrt(x * x + y * y);
        const double L = std::log(rho);
        const double phi = 3.0 * L * L + 9.0 * rho;
        const double dphi = 6.0 * L / rho + 9.0; // φ'(ρ)
        const double c = std::cos(phi);
        return {c * dphi * x / rho, c * dphi * y / rho};
    }

    // -nabla^2 (u)
    double f(Point p) const override {
        const double x = p.x + a;
        const double y = p.y + a;
        const double rho = std::sqrt(x * x + y * y);
        const double L = std::log(rho);
        const double phi = 3.0 * L * L + 9.0 * rho;
        const double s = std::sin(phi), c = std::cos(phi);
        const double dphi = 6.0 * L / rho + 9.0;            // φ'(ρ)
        const double d2phi = 6.0 * (1.0 - L) / (rho * rho); // φ''(ρ)
        const double ur = c * dphi;
        const double urr = -s * dphi * dphi + c * d2phi;
        const double lap = urr + ur / rho;
        return -lap;
    }
};


////////////////////////////////////////////////////////////////////////////////////
// Homework 3.6: quadrature selection and grid-convergence studies
////////////////////////////////////////////////////////////////////////////////////
std::unique_ptr<Poisson1D> make_fem36_1d(size_t n, int p, int q, const std::shared_ptr<ITestData>& data) {
    auto grid = std::make_shared<Grid1D>(0, 1, n);
    switch (p) {
    case 1: return std::make_unique<Poisson1D_Linear>(grid, data, q);
    case 2: return std::make_unique<Poisson1D_Quadratic>(grid, data, q);
    case 3: return std::make_unique<Poisson1D_Cubic>(grid, data, q);
    default: throw std::runtime_error("Invalid 1D element order");
    }
}

std::array<int, 4> choose_fem36_1d_quadratures(const std::shared_ptr<ITestData>& data) {
    std::ofstream csv("fem36_1d_quadrature.csv"), chosen("fem36_1d_selected.csv");
    REQUIRE(csv.good());
    REQUIRE(chosen.good());
    csv << std::setprecision(17) << "n_cells,order,gauss_poly,dof,L2,status\n";
    chosen << "order,gauss_poly\n";
    std::array<int, 4> result{};
    const std::array<size_t, 2> grids{10, 20};
    for (int p = 1; p <= 3; ++p) {
        std::array<std::array<double, 7>, 2> error{};
        for (size_t g = 0; g < grids.size(); ++g) {
            size_t n = grids[g];
            for (int q = 1; q <= 6; ++q) {
                const size_t dof = size_t(p) * n + 1;
                csv << n << ',' << p << ',' << q << ',' << dof << ',';
                // Fewer than p Gauss nodes cannot give full rank to the 1D stiffness matrix.
                if (q < p) {
                    csv << ",underintegrated_singular_expected\n";
                    continue;
                }
                auto worker = make_fem36_1d(n, p, q, data);
                REQUIRE(worker->n_bases() == dof);
                double e = worker->solve();
                REQUIRE(std::isfinite(e));
                REQUIRE(e > 0.0);
                error[g][q] = e;
                csv << e << ",ok\n";
            }
        }
        // Require the plateau on BOTH coarse grids; compare to the largest available quadrature.
        for (int candidate = p; candidate <= 6; ++candidate) {
            bool stable = true;
            for (size_t g = 0; g < grids.size(); ++g) {
                for (int q = candidate; q <= 6; ++q) {
                    const double ref = error[g][6];
                    if (std::abs(error[g][q] - ref) > 1e-11 + 1e-8 * std::abs(ref)) stable = false;
                }
            }
            if (stable) {
                result[p] = candidate;
                break;
            }
        }
        REQUIRE(result[p] > 0);
        CHECK(result[p] == p + 1);
        chosen << p << ',' << result[p] << '\n';
        std::cout << "1D order=" << p << ", selected Gauss=" << result[p] << std::endl;
    }
    return result;
}

std::shared_ptr<IGrid> make_fem36_2d_grid(size_t n, bool mixed) {
    if (!mixed) return std::make_shared<RegularGrid2D>(0, 1, 0, 1, n, n);
    const size_t target = n == 447 ? 200000 : n * n;
    const std::string file = test_directory_file("tetragrid_" + std::to_string(target) + ".vtk");
    INFO("Required mesh: " << file);
    REQUIRE(std::filesystem::exists(file));
    return UnstructuredGrid2D::vtk_read_p(file, true);
}

std::unique_ptr<Poisson2D> make_fem36_2d(const std::shared_ptr<IGrid>& grid, int p, int q,
                                      const std::shared_ptr<ITestData>& data) {
    if (p == 1) return std::make_unique<Poisson2D_Linear>(grid, data, q);
    if (p == 2) return std::make_unique<Poisson2D_Quadratic>(grid, data, q);
    throw std::runtime_error("Invalid 2D element order");
}

size_t fem36_expected_dofs(const IGrid& grid, int p) {
    if (p == 1) return grid.n_points();
    size_t nq = 0;
    for (size_t i = 0; i < grid.n_cells(); ++i) {
        if (grid.tab_cell_point(i).size() == 4) ++nq;
    }
    return grid.n_points() + grid.n_faces() + nq;
}

std::array<int, 3> choose_fem36_2d_quadratures(bool mixed, const std::shared_ptr<ITestData>& data) {
    const std::string family = mixed ? "tetragrid" : "regular";
    std::ofstream csv("fem36_2d_" + family + "_quadrature.csv");
    std::ofstream chosen("fem36_2d_" + family + "_selected.csv");
    REQUIRE(csv.good());
    REQUIRE(chosen.good());
    csv << std::setprecision(17) << "target_cells,actual_cells,order,gauss_poly,dof,L2,status\n";
    chosen << "order,gauss_poly,plateau_confirmed\n";
    const std::array<size_t, 2> levels{10, 20};
    std::array<int, 3> result{};
    for (int p = 1; p <= 2; ++p) {
        std::array<std::array<double, 7>, 2> error{};
        // Reduced tensor quadrature has spurious zero-energy modes on quadrangles.
        const int min_q = p + 1;
        for (size_t g = 0; g < levels.size(); ++g) {
            size_t n = levels[g];
            auto grid = make_fem36_2d_grid(n, mixed);
            const size_t dof = fem36_expected_dofs(*grid, p);
            for (int q = 1; q <= 6; ++q) {
                csv << n * n << ',' << grid->n_cells() << ',' << p << ',' << q << ',' << dof << ',';
                if (q < min_q) {
                    csv << ",underintegrated_singular_expected\n";
                    continue;
                }
                auto worker = make_fem36_2d(grid, p, q, data);
                REQUIRE(worker->n_bases() == dof);
                double e = worker->solve();
                REQUIRE(std::isfinite(e));
                REQUIRE(e > 0.0);
                error[g][q] = e;
                csv << e << ",ok\n";
            }
        }
        bool confirmed = false;
        for (int candidate = min_q; candidate <= 6; ++candidate) {
            bool stable = true;
            for (size_t g = 0; g < levels.size(); ++g) {
                for (int q = candidate; q <= 6; ++q) {
                    const double ref = error[g][6];
                    if (std::abs(error[g][q] - ref) > 1e-11 + 1e-7 * std::abs(ref)) stable = false;
                }
            }
            if (stable) {
                result[p] = candidate;
                confirmed = candidate < 6;
                break;
            }
        }
        REQUIRE(result[p] > 0);
        if (!confirmed) WARN("No confirmed plateau below q=6; use maximal available quadrature");
        chosen << p << ',' << result[p] << ',' << (confirmed ? "yes" : "no") << '\n';
        std::cout << family << ", order=" << p << ", selected Gauss=" << result[p] << std::endl;
    }
    return result;
}

void run_fem36_2d(bool mixed) {
    auto data = std::make_shared<TestProblem2D>();
    const std::string family = mixed ? "tetragrid" : "regular";
    const auto gauss = choose_fem36_2d_quadratures(mixed, data);
    const std::array<size_t, 7> levels{10, 20, 40, 80, 160, 320, 447};
    std::ofstream csv("fem36_2d_" + family + "_convergence.csv");
    REQUIRE(csv.good());
    csv << std::setprecision(17) << "n,target_cells,actual_cells,order,gauss_poly,dof,L2\n";
    std::array<double, 3> err_last{};
    for (int p = 1; p <= 2; ++p) {
        double e160 = 0.0, e320 = 0.0;
        size_t N160 = 0, N320 = 0;
        for (size_t n: levels) {
            auto grid = make_fem36_2d_grid(n, mixed);
            auto worker = make_fem36_2d(grid, p, gauss[p], data);
            REQUIRE(worker->n_bases() == fem36_expected_dofs(*grid, p));
            if (!mixed) {
                const size_t k = size_t(p) * n + 1;
                CHECK(worker->n_bases() == k * k);
            }
            double e = worker->solve();
            REQUIRE(std::isfinite(e));
            REQUIRE(e > 0.0);
            if (n == 160) {
                e160 = e;
                N160 = grid->n_cells();
            }
            if (n == 320) {
                e320 = e;
                N320 = grid->n_cells();
            }
            if (n == levels.back()) err_last[p] = e;
            const size_t target = mixed && n == 447 ? 200000 : n * n;
            csv << n << ',' << target << ',' << grid->n_cells() << ',' << p << ',' << gauss[p]
                << ',' << worker->n_bases() << ',' << e << '\n';
            csv.flush();
            std::cout << family << " p=" << p << " q=" << gauss[p] << " N=" << grid->n_cells()
                      << " L2=" << std::setprecision(10) << e << std::endl;
            worker->save_high_order_vtk("fem36_2d_" + family + "_p=" + std::to_string(p)
                                        + "_n=" + std::to_string(n) + ".vtk");
        }
        CHECK(e320 < e160);
        const double observed = std::log(e160 / e320) / std::log(std::sqrt(double(N320) / double(N160)));
        std::cout << family << " observed convergence order=" << observed << " (160 -> 320)" << std::endl;
        // Record observed order on actual unstructured meshes; do not impose an ideal order.
        if (!mixed) CHECK(std::abs(observed - double(p + 1)) < 0.6);
    }
    CHECK(err_last[2] < err_last[1]);
}

} // namespace

TEST_CASE("Poisson-fem 1D solver, linear segment elements", "[poisson1-femho-linear]") {
    std::cout << std::endl << "--- [poisson1-femho-linear] --- " << std::endl;

    auto grid = std::make_shared<Grid1D>(0, 1, 10);
    auto test_data = std::make_shared<TestProblem1D>();
    Poisson1D_Linear worker(grid, test_data);
    double nrm = worker.solve();
    std::cout << grid->n_cells() << " " << nrm << std::endl;

    CHECK(nrm == Approx(3.90513).margin(1e-3));
}

TEST_CASE("Poisson-fem 1D solver, quadratic segment elements", "[poisson1-femho-quadratic]") {
    std::cout << std::endl << "--- [poisson1-femho-quadratic] --- " << std::endl;

    auto grid = std::make_shared<Grid1D>(0, 1, 10);
    auto test_data = std::make_shared<TestProblem1D>();
    Poisson1D_Quadratic worker(grid, test_data);
    double nrm = worker.solve();
    std::cout << grid->n_cells() << " " << nrm << std::endl;

    CHECK(nrm == Approx(0.0797137).margin(1e-6));
}

TEST_CASE("Poisson-fem 1D solver, cubic segment elements", "[poisson1-femho-cubic]") {
    std::cout << std::endl << "--- [poisson1-femho-cubic] --- " << std::endl;

    auto grid = std::make_shared<Grid1D>(0, 1, 10);
    auto test_data = std::make_shared<TestProblem1D>();
    Poisson1D_Cubic worker(grid, test_data); // default quadrature: gauss_poly = 5
    double nrm = worker.solve();
    std::cout << grid->n_cells() << " " << nrm << std::endl;

    // reference value from an independent implementation (equidistant element nodes)
    CHECK(nrm == Approx(0.034774).margin(1e-6));
}

TEST_CASE("Poisson-fem 2D solver, linear elements", "[poisson2-femho-linear]") {
    std::cout << std::endl << "--- [poisson2-femho-linear] --- " << std::endl;

    auto grid = std::make_shared<RegularGrid2D>(0, 1, 0, 1, 10, 10);
    auto test_data = std::make_shared<TestProblem2D>();
    Poisson2D_Linear worker(grid, test_data);
    double nrm = worker.solve();
    std::cout << grid->n_cells() << " " << nrm << std::endl;

    CHECK(nrm == Approx(1.3460651926).margin(1e-6));
}


////////////////////////////////////////////////////////////////////////////////////
// Homework 3.6: explicit study tests
////////////////////////////////////////////////////////////////////////////////////
TEST_CASE("Poisson-fem 2D solver, quadratic elements", "[poisson2-femho-quadratic]") {
    auto grid = std::make_shared<RegularGrid2D>(0, 1, 0, 1, 10, 10);
    auto data = std::make_shared<TestProblem2D>();
    Poisson2D_Quadratic worker(grid, data);
    CHECK(worker.n_bases() == 441);
    double nrm = worker.solve();
    CHECK(std::isfinite(nrm));
    CHECK(nrm > 0.0);
}

TEST_CASE("Homework 3.6 point 1: quadratures and mesh convergence", "[.][fem36-point1]") {
    auto data = std::make_shared<TestProblem1D>();
    const auto gauss = choose_fem36_1d_quadratures(data);
    const std::array<size_t, 11> grids{10, 20, 40, 80, 160, 320, 640, 1000, 2000, 4000, 10000};
    std::ofstream csv("fem36_1d_convergence.csv");
    REQUIRE(csv.good());
    csv << std::setprecision(17) << "n_cells,order,gauss_poly,dof,L2\n";
    for (int p = 1; p <= 3; ++p) {
        double err80 = 0.0, err160 = 0.0;
        for (size_t n: grids) {
            auto worker = make_fem36_1d(n, p, gauss[p], data);
            REQUIRE(worker->n_bases() == size_t(p) * n + 1);
            double e = worker->solve();
            REQUIRE(std::isfinite(e));
            REQUIRE(e > 0.0);
            if (n == 80) err80 = e;
            if (n == 160) err160 = e;
            csv << n << ',' << p << ',' << gauss[p] << ',' << worker->n_bases() << ',' << e << '\n';
            csv.flush();
            std::cout << "1D p=" << p << " q=" << gauss[p] << " N=" << n
                      << " L2=" << std::setprecision(10) << e << std::endl;
            worker->save_profile_vtk("fem36_1d_p=" + std::to_string(p) + "_n=" + std::to_string(n) + ".vtk");
        }
        // The most refined cubic grids may reach roundoff; assess the asymptotic range.
        const double observed = std::log(err80 / err160) / std::log(2.0);
        INFO("Observed convergence order 80->160: " << observed);
        CHECK(std::abs(observed - double(p + 1)) < 0.5);
    }
}

TEST_CASE("Homework 3.6 point 2: regular grids", "[.][fem36-point2]") {
    run_fem36_2d(false);
}

TEST_CASE("Homework 3.6 point 3: mixed grids", "[.][fem36-point3]") {
    run_fem36_2d(true);
}
