#ifndef PSUM_RUNTIME_POISSON_HPP
#define PSUM_RUNTIME_POISSON_HPP

// Poisson solvers behind the C interface
// solver_kind follows psum_runtime_api.h (a 4-value enum: 1d / 2d cartesian / 2d axisymmetric / 3d).

#include <psum/psum.hpp>
#include "field_solver/Poisson_solver_1d.hpp"
#include "field_solver/Poisson_solver_2d.hpp"
#include "field_solver/Poisson_solver_3d.hpp"
#include "field_solver/boundary_creator/Dirichlet.hpp"
#include "field_solver/boundary_creator/Neumann.hpp"
#include "field_solver/boundary_creator/Robin.hpp"
#include "poisson/poisson_body.hpp"
#include "psum_runtime/status.hpp"
#include "psum_runtime/macros.h"
#include "engine/failure.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <string>
#include <vector>

namespace psum_runtime {

namespace poisson {

    namespace fs = psum::field_solver;
    namespace fsb = psum::field_solver::boundary_creator;

    // a refusal with its reason: what the functions of this header return when they will not go on
    inline int refuse(failure& f, int code, std::string why) { return f.report(psum_status(code), std::move(why)); }

    using grid1 = psum::field::simple_grid<1>;
    using grid2 = psum::field::simple_grid<2>;
    using grid3 = psum::field::simple_grid<3>;
    template <int Dim>
    using field1 = psum::field::device_field<Dim, psum::field::var_loc::nodeCentered, double, 1>;
    template <int Dim>
    using host_field1 = psum::field::host_field<Dim, psum::field::var_loc::nodeCentered, double, 1>;

    inline constexpr const char* edge_names[3][6] = {
        {"L", "R"},
        {"N", "S", "E", "W"},
        {"Xpos", "Xneg", "Ypos", "Yneg", "Zpos", "Zneg"}
    };
    // outward unit normals, same order as the edge names
    inline constexpr double edge_normals[3][6][3] = {
        {{-1, 0, 0}, {1, 0, 0}},
        {{0, 1, 0}, {0, -1, 0}, {1, 0, 0}, {-1, 0, 0}},
        {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}}
    };

    // the face of the axisymmetric slot that lies on the axis: it is a Neumann face, whatever the
    // caller wrote for it
    inline constexpr int axisymmetric_axis_face = 1;

    // one solver per dimension slot, initialized at most once.
    struct slots {
        std::optional<fs::Poisson_solver_1d> s1;
        std::optional<fs::Poisson_solver_2d> s2;
        std::optional<fs::Poisson_solver_3d> s3;
        // dim d solved through the built-in native path because the
        // requested backend is not registered in this build
        bool native_forced[4] = {};
        // the names of the conductor bodies: the ones is_conductor_name answers to
        std::vector<std::string> conductors;
    };

    inline std::string value_key(int dim, int edge) {
        return "poisson" + std::to_string(dim) + "d_bc_" + edge_names[dim - 1][edge];
    }

    template <typename Mng>
    double* value_ptr(Mng& mng, const std::string& key) {
        return &mng.template obj<double>(key);
    }

    // bc = value_ref: the boundary reads the managed double at every
    // evaluation, surviving the solver's copy of the boundary lists
    template <int Dim>
    std::function<double(const std::array<double, Dim>&)> value_ref(const double* p) {
        return [p](const std::array<double, Dim>&) { return *p; };
    }

    inline fs::mixed_boundary_1d robin_1(const grid1& g,
                                            psum::field::boundary_direction_1d dir,
                                            double c0, double nx) {
        return fsb::Robin_point(g, dir, [c0, nx](double x) {
            double r = x - c0;
            return std::make_pair(1.0, r * r / (r * nx));
        });
    }
    inline fs::mixed_boundary_2d robin_2(const grid2& g,
                                            psum::field::boundary_direction_2d dir,
                                            const double* c, const double* n) {
        return fsb::Robin_Line(g, dir, [c0 = c[0], c1 = c[1], nx = n[0], ny = n[1]](
                                    double x, double y) {
            double rx = x - c0, ry = y - c1;
            return std::make_pair(1.0, (rx * rx + ry * ry) / (rx * nx + ry * ny));
        });
    }
    inline fs::mixed_boundary_3d robin_3(const grid3& g,
                                            psum::field::boundary_direction_3d dir,
                                            const double* c, const double* n) {
        return fsb::Robin_plane(g, dir, [c0 = c[0], c1 = c[1], c2 = c[2],
                                            nx = n[0], ny = n[1], nz = n[2]](
                                    double x, double y, double z) {
            double rx = x - c0, ry = y - c1, rz = z - c2;
            return std::make_pair(1.0, (rx * rx + ry * ry + rz * rz) /
                                            (rx * nx + ry * ny + rz * nz));
        });
    }

    struct body_cond {
        // the meshes, referred to by index
        std::vector<poisson_body> bodies;
        struct conductor {
            size_t body;
            std::string name;
            double value;
        };
        std::vector<conductor> conductor_bodies;
        struct dielectric {
            size_t body;
            double epsilon;
        };
        std::vector<dielectric> dielectric_bodies;
        int mapping = body_slice;
        double slice_z = 0.0;
    };

    // how a solver of `bodyc` reads one body
    inline poisson_body_view body_view(const poisson_body* body, const body_cond& bodyc, bool cylindrical) {
        return poisson_body_view{body, cylindrical, bodyc.mapping, bodyc.slice_z};
    }

    // whether any conductor body of `bodyc` holds a node of `g`: with no Dirichlet or
    // Robin face they are what gives the potential its value
    template <int Dim>
    bool conductor_holds_a_node(const psum::field::simple_grid<Dim>& g, const body_cond& bodyc, bool cylindrical) {
        for (const auto& c : bodyc.conductor_bodies) {
            std::vector<unsigned char> inside;
            mark_nodes(g, body_view(&bodyc.bodies[c.body], bodyc, cylindrical), {}, inside);
            if (std::count(inside.begin(), inside.end(), 1)) return true;
        }
        return false;
    }

    // every node of `g` that `view` finds inside a body, held at the value
    // behind `v`: one scanline pass over the grid marks them all
    template <int Dim>
    fs::fixed_boundary<Dim> body_boundary(const psum::field::simple_grid<Dim>& g,
                                            const poisson_body_view& view, const double* v) {
        std::vector<unsigned char> inside;
        mark_nodes(g, view, {}, inside);
        std::unordered_map<size_t, std::array<double, Dim>> nodes;
        // room for all of them at once: no rehashing on the way up
        nodes.reserve(size_t(std::count(inside.begin(), inside.end(), 1)));
        for (size_t i = 0; i < inside.size(); i++) {
            if (!inside[i]) continue;
            auto p = g.template position<psum::field::grid_element::node>(i);
            std::array<double, Dim> a;
            for (int c = 0; c < Dim; c++) a[c] = p[c];
            nodes[i] = a;
        }
        fs::fixed_boundary<Dim> b;
        b.set_related_elements(nodes);
        b = value_ref<Dim>(v);
        return b;
    }

    // the body test on the face midpoints of a grid, where the solvers sample epsilon.
    template <int Dim>
    class face_lattice {
    public:
        face_lattice(const psum::field::simple_grid<Dim>& g, const poisson_body_view& view) : view_(view) {
            const auto& lower = g.get_lower_bounds();
            const auto& delta = g.get_deltas();
            const auto& cells = g.get_cell_num();
            for (int c = 0; c < Dim; c++) {
                lower_[c] = lower[c];
                delta_[c] = delta[c];
                nodes_[c] = size_t(cells[c]) + 1;
                std::array<double, Dim> shift{};
                shift[c] = 0.5;
                mark_nodes(g, view, shift, mask_[c]);
            }
        }

        template <typename... Coords>
        bool inside(Coords... coords) const {
            const double p[] = {double(coords)...};
            int half = -1;
            size_t flat = 0;
            for (int c = 0; c < Dim; c++) {
                const double u = (p[c] - lower_[c]) / delta_[c];
                const double f = u - std::floor(u);
                size_t idx;
                if (f < 1e-6 || f > 1.0 - 1e-6) {
                    idx = size_t(f < 0.5 ? std::floor(u) : std::floor(u) + 1.0);   // on a node plane
                } else if (std::fabs(f - 0.5) < 1e-6) {
                    if (half >= 0) return view_(coords...);
                    idx = size_t(std::floor(u));   // on a face midpoint
                    half = c;
                } else {
                    return view_(coords...);
                }
                if (idx >= nodes_[c]) return view_(coords...);
                flat = flat * nodes_[c] + idx;
            }
            if (half < 0) return view_(coords...);
            return mask_[half][flat] != 0;
        }

    private:
        poisson_body_view view_;
        std::array<double, Dim> lower_{};
        std::array<double, Dim> delta_{};
        std::array<size_t, Dim> nodes_{};
        std::array<std::vector<unsigned char>, Dim> mask_;
    };

    // one dielectric body on the face midpoints of a grid
    template <int Dim>
    struct dielectric_layer {
        dielectric_layer(const psum::field::simple_grid<Dim>& g, const poisson_body_view& view, double eps)
            : lattice(g, view), epsilon(eps) {}
        template <typename... Coords>
        bool inside(Coords... coords) const { return lattice.inside(coords...); }
        face_lattice<Dim> lattice;
        double epsilon;
    };

    // the permittivity over a grid carrying dielectric bodies: the
    // background outside them, and of the last body a point falls in
    template <int Dim>
    auto dielectric_function(const psum::field::simple_grid<Dim>& g, const body_cond& bodyc,
                             bool cylindrical, double background) {
        auto layers = std::make_shared<std::vector<dielectric_layer<Dim>>>();
        for (const auto& d : bodyc.dielectric_bodies)
            layers->emplace_back(g, body_view(&bodyc.bodies[d.body], bodyc, cylindrical), d.epsilon);
        return [layers, background](auto... coords) {
            for (auto it = layers->rbegin(); it != layers->rend(); ++it)
                if (it->inside(coords...)) return it->epsilon;
            return background;
        };
    }

    inline bool robin_center_behind(int dim, bool cylindrical, const int* bc_kinds,
                                    const double* center, const double* lower, const double* upper) {
        for (int b = 0; b < 2 * dim; b++) {
            if (((cylindrical && b == axisymmetric_axis_face) ? PSUM_BC_NEUMANN : bc_kinds[b]) != PSUM_BC_ROBIN) continue;   // the axis takes no Robin
            const double* n = edge_normals[dim - 1][b];
            double d = 0.0;
            for (int a = 0; a < dim; a++) d += n[a] * ((n[a] > 0.0 ? upper[a] : lower[a]) - center[a]);
            if (!(d > 0.0)) return false;
        }
        return true;
    }

    template <typename Mng>
    int init(failure& f, Mng& mng, slots& s, int solver_kind, const int* bc_kinds,
                const double* robin_center, const char* grid_name,
                const char* backend_name, const char* options,
                double epsilon = 8.854e-12, const body_cond& bodyc = {},
                const std::function<int(failure&, const std::vector<std::string>&)>& claim = {}) {
        if (solver_kind < PSUM_POISSON_1D || solver_kind > PSUM_POISSON_3D)
            return refuse(f, PSUM_ERR_ARG, "solver_kind is not one of the four PSUM_POISSON_* values");
        const int dim = (solver_kind == PSUM_POISSON_1D) ? 1 : (solver_kind == PSUM_POISSON_3D) ? 3 : 2;
        const bool cylindrical = (solver_kind == PSUM_POISSON_2D_AXISYMMETRIC);
        // the axis face of the axisymmetric slot is a Neumann face, whatever the caller wrote there
        const auto kind_of = [&](int b) { return (cylindrical && b == axisymmetric_axis_face) ? PSUM_BC_NEUMANN : bc_kinds[b]; };
        if (!bc_kinds) return refuse(f, PSUM_ERR_ARG, "bc_kinds is null: 2*dim entries are needed, one PSUM_BC_* value a face");
        for (int b = 0; b < 2 * dim; b++)
            if (bc_kinds[b] < 0 || bc_kinds[b] > PSUM_BC_NEUMANN)
                return refuse(f, PSUM_ERR_ARG, "bc_kinds[" + std::to_string(b) + "] is " + std::to_string(bc_kinds[b])
                                       + ", not one of the four PSUM_BC_* values");
        bool has_robin = false;
        for (int b = 0; b < 2 * dim; b++) has_robin |= (kind_of(b) == 2);
        if (has_robin && !robin_center) return refuse(f, PSUM_ERR_ARG, "a Robin face needs robin_center: the center its condition reads, (x - c).n");
        // the 1d slot takes no body: its problem does not vary across x, so a
        // mesh in space is nothing to it. One passed in any way is refused
        if (dim == 1 && (!bodyc.bodies.empty() || !bodyc.conductor_bodies.empty()
                         || !bodyc.dielectric_bodies.empty()))
            return refuse(f, PSUM_ERR_UNSUPPORTED, "the 1d slot takes no body: bodies are for the 2d and 3d slots");
        std::string backend = backend_name ? backend_name : "";
        // all Neumann, or all periodic, leaves the potential free, unless a conductor body gives it its value
        bool given_by_a_face = false;
        for (int b = 0; b < 2 * dim; b++) given_by_a_face |= (kind_of(b) == PSUM_BC_DIRICHLET || kind_of(b) == PSUM_BC_ROBIN);
        if (!given_by_a_face && bodyc.conductor_bodies.empty())
            return refuse(f, PSUM_ERR_ARG, "nothing gives the potential a value: every face is Neumann or periodic (the axis face of an axisymmetric slot always is), and there is no conductor body");
        for (const auto& c : bodyc.conductor_bodies)
            if (c.body >= bodyc.bodies.size() || c.name.empty())
                return refuse(f, PSUM_ERR_ARG, "a conductor body points off the list of bodies, or names nothing for its value");
        for (const auto& d : bodyc.dielectric_bodies)
            if (d.body >= bodyc.bodies.size() || !(d.epsilon > 0.0))
                return refuse(f, PSUM_ERR_ARG, "a dielectric body points off the list of bodies, or its epsilon is not positive");
        if (bodyc.mapping != body_slice && bodyc.mapping != body_project)
            return refuse(f, PSUM_ERR_ARG, "body_mapping is neither PSUM_BODY_SLICE nor PSUM_BODY_PROJECT");
        std::string opts = options ? options : "";
        if (!backend.empty() && backend != "native"
            && get_solver_funcs(backend.c_str()).init == nullptr) {
            // backend unavailable in this build (e.g. gpu-less): degrade
            // to the built-in native solver; solve_d then round-trips
            // through the host for that dimension
            std::cerr << "poisson: backend '" << backend
                      << "' not registered, degrading to native" << std::endl;
            backend = "native";
        }
        if ((dim == 1 && s.s1) || (dim == 2 && s.s2) || (dim == 3 && s.s3))
            return refuse(f, PSUM_ERR_EXISTS, "that slot is initialized already: one init per slot");
        // the grid has to be there, whichever dimension: said before anything is made
        const bool has_grid = (grid_name && dim == 1 && mng.template contains<grid1>(grid_name))
                           || (grid_name && dim == 2 && mng.template contains<grid2>(grid_name))
                           || (grid_name && dim == 3 && mng.template contains<grid3>(grid_name));
        if (!has_grid) return refuse(f, PSUM_ERR_ARG, std::string("the grid '") + grid_name + "' is not there");
        // the Robin center, against the grid: said before anything is made
        if (has_robin) {
            double lower[3] = {0.0, 0.0, 0.0}, upper[3] = {0.0, 0.0, 0.0};
            const auto bounds = [&](const auto& g) {
                for (int a = 0; a < dim; a++) lower[a] = g.get_lower_bounds()[a], upper[a] = g.get_upper_bounds()[a];
            };
            if (dim == 1) bounds(mng.template obj<grid1>(grid_name));
            else if (dim == 2) bounds(mng.template obj<grid2>(grid_name));
            else bounds(mng.template obj<grid3>(grid_name));
            if (!robin_center_behind(dim, cylindrical, bc_kinds, robin_center, lower, upper))
                return refuse(f, PSUM_ERR_ARG, "the Robin center of the grid '" + std::string(grid_name)
                                    + "' has to lie behind every Robin face: a Robin face reads (x - c).n");
        }
        // the doubles init keeps by name are taken through `claim` before anything is made:
        // a name under a scalar of another kind is refused by the family, with its name
        // a conductor given no value (NaN) is held at what the double of its name says already: there has to be
        // one, in memory or in the file the manager is bound to
        for (const auto& c : bodyc.conductor_bodies)
            if (std::isnan(c.value) && !(mng.template contains<double>(c.name) || mng.template available_in_file<double>(c.name)))
                return refuse(f, PSUM_ERR_ARG, "the conductor '" + c.name + "' is given no value, and the engine holds no double of that name");
        if (claim) {
            std::vector<std::string> names;
            for (int b = 0; b < 2 * dim; b++) {
                const int kind = kind_of(b);   // a periodic face takes no value
                if (kind != PSUM_BC_PERIODIC) names.push_back(value_key(dim, b));
            }
            for (const auto& c : bodyc.conductor_bodies) names.push_back(c.name);
            const int taken = claim(f, names);
            if (taken) return taken;
        }
        s.native_forced[dim] = false;
        
        auto ready = [&]() {
            for (const auto& c : bodyc.conductor_bodies) s.conductors.push_back(c.name);
            s.native_forced[dim] = backend.empty() || backend == "native";   // a name left out is the native one as well
            return PSUM_OK;
        };
        
        // the slot, given back when nothing was made of it
        auto give_back = [&] { if (dim == 1) s.s1.reset(); else if (dim == 2) s.s2.reset(); else s.s3.reset(); };
        try {
        switch (dim) {
        case 1: {
            if (!mng.template contains<grid1>(grid_name)) return refuse(f, PSUM_ERR_ARG, std::string("the grid '") + grid_name + "' is not there");
            auto& g = mng.template obj<grid1>(grid_name);
            std::vector<fs::mixed_boundary_1d> mixed;
            std::vector<fs::fixed_boundary_1d> fixed;
            for (int b = 0; b < 2; b++) {
                auto dir = psum::field::boundary_direction_1d(b);
                std::string key = value_key(1, b);
                if (bc_kinds[b] == PSUM_BC_DIRICHLET) {
                    auto bc = fsb::Dirichlet_point(g, dir);
                    bc = value_ref<1>(value_ptr(mng, key));
                    fixed.push_back(bc);
                } else if (bc_kinds[b] == PSUM_BC_ROBIN) {
                    auto bc = robin_1(g, dir, robin_center[0],
                                        edge_normals[0][b][0]);
                    bc = value_ref<1>(value_ptr(mng, key));
                    mixed.push_back(bc);
                } else if (bc_kinds[b] == PSUM_BC_NEUMANN) {
                    auto bc = fsb::Neumann_point(g, dir);
                    bc = value_ref<1>(value_ptr(mng, key));
                    mixed.push_back(bc);
                }
            }
            // the lists of this solver, built once and before the slot is
            // marked initialized: one too long is refused
            fs::mixed_boundary_1d_list mixed_list;
            fs::fixed_boundary_1d_list fixed_list;
            mixed_list.set_related_boundaries(std::move(mixed));
            fixed_list.set_related_boundaries(std::move(fixed));
            s.s1.emplace();
            s.s1->init(backend.empty() ? "native" : backend, g, mixed_list, fixed_list, epsilon);
            return ready();
        }
        case 2: {
            if (!mng.template contains<grid2>(grid_name)) return refuse(f, PSUM_ERR_ARG, std::string("the grid '") + grid_name + "' is not there");
            auto& g = mng.template obj<grid2>(grid_name);
            std::vector<fs::mixed_boundary_2d> mixed;
            std::vector<fs::fixed_boundary_2d> fixed;
            for (int b = 0; b < 4; b++) {
                if (bc_kinds[b] == PSUM_BC_PERIODIC) continue;
                auto dir = psum::field::boundary_direction_2d(b);
                std::string key = value_key(2, b);
                const double* n = edge_normals[1][b];
                const int kind = kind_of(b);
                if (kind == PSUM_BC_DIRICHLET) {
                    auto bc = fsb::Dirichlet_line(g, dir);
                    bc = value_ref<2>(value_ptr(mng, key));
                    fixed.push_back(bc);
                } else if (kind == PSUM_BC_ROBIN) {
                    auto bc = robin_2(g, dir, robin_center, n);
                    bc = value_ref<2>(value_ptr(mng, key));
                    mixed.push_back(bc);
                } else {
                    auto bc = fsb::Neumann_line(g, dir);
                    bc = value_ref<2>(value_ptr(mng, key));
                    mixed.push_back(bc);
                }
            }
            // the bodies come last: they cover the edges where they overlap,
            // and a later body an earlier one
            for (const auto& c : bodyc.conductor_bodies) {
                // the value goes to the managed double of the conductor's name
                double* v = value_ptr(mng, c.name);
                if (!std::isnan(c.value)) *v = c.value;   // NaN: the double is kept as it is
                fixed.push_back(body_boundary(g, body_view(&bodyc.bodies[c.body], bodyc, cylindrical), v));
            }
            if (!given_by_a_face && !conductor_holds_a_node(g, bodyc, cylindrical))
                return refuse(f, PSUM_ERR_ARG, "no conductor body lies on the grid: nothing gives the potential a value");
            // the lists of this solver, built once and before the slot is
            // marked initialized: one too long is refused
            fs::mixed_boundary_2d_list mixed_list;
            fs::fixed_boundary_2d_list fixed_list;
            mixed_list.set_related_boundaries(std::move(mixed));
            fixed_list.set_related_boundaries(std::move(fixed));
            s.s2.emplace();
            if (!opts.empty()) s.s2->set_options(opts);
            if (!bodyc.dielectric_bodies.empty()) {
                s.s2->init(backend.empty() ? "native" : backend, g,
                           cylindrical ? fs::Poisson_solver_2d::Cylindrical
                                       : fs::Poisson_solver_2d::Cartesian,
                           mixed_list,
                           fixed_list,
                           dielectric_function(g, bodyc, cylindrical, epsilon));
            } else {
                s.s2->init(backend.empty() ? "native" : backend, g,
                           cylindrical ? fs::Poisson_solver_2d::Cylindrical
                                       : fs::Poisson_solver_2d::Cartesian,
                           mixed_list,
                           fixed_list, epsilon);
            }
            return ready();
        }
        case 3: {
            if (!mng.template contains<grid3>(grid_name)) return refuse(f, PSUM_ERR_ARG, std::string("the grid '") + grid_name + "' is not there");
            auto& g = mng.template obj<grid3>(grid_name);
            std::vector<fs::mixed_boundary_3d> mixed;
            std::vector<fs::fixed_boundary_3d> fixed;
            for (int b = 0; b < 6; b++) {
                if (bc_kinds[b] == PSUM_BC_PERIODIC) continue;
                auto dir = psum::field::boundary_direction_3d(b);
                std::string key = value_key(3, b);
                const double* n = edge_normals[2][b];
                if (bc_kinds[b] == PSUM_BC_DIRICHLET) {
                    auto bc = fsb::Dirichlet_plane(g, dir);
                    bc = value_ref<3>(value_ptr(mng, key));
                    fixed.push_back(bc);
                } else if (bc_kinds[b] == PSUM_BC_ROBIN) {
                    auto bc = robin_3(g, dir, robin_center, n);
                    bc = value_ref<3>(value_ptr(mng, key));
                    mixed.push_back(bc);
                } else {
                    auto bc = fsb::Neumann_plane(g, dir);
                    bc = value_ref<3>(value_ptr(mng, key));
                    mixed.push_back(bc);
                }
            }
            // the bodies come last: they cover the faces where they overlap,
            // and a later body an earlier one
            for (const auto& c : bodyc.conductor_bodies) {
                // the value goes to the managed double of the conductor's name
                double* v = value_ptr(mng, c.name);
                if (!std::isnan(c.value)) *v = c.value;   // NaN: the double is kept as it is
                fixed.push_back(body_boundary(g, body_view(&bodyc.bodies[c.body], bodyc, false), v));
            }
            if (!given_by_a_face && !conductor_holds_a_node(g, bodyc, false))
                return refuse(f, PSUM_ERR_ARG, "no conductor body lies on the grid: nothing gives the potential a value");
            // the lists of this solver, built once and before the slot is
            // marked initialized: one too long is refused
            fs::mixed_boundary_3d_list mixed_list;
            fs::fixed_boundary_3d_list fixed_list;
            mixed_list.set_related_boundaries(std::move(mixed));
            fixed_list.set_related_boundaries(std::move(fixed));
            s.s3.emplace();
            if (!opts.empty()) s.s3->set_options(opts);
            if (!bodyc.dielectric_bodies.empty()) {
                s.s3->init(backend.empty() ? "native" : backend, g,
                           fs::Poisson_solver_3d::Cartesian,
                           mixed_list,
                           fixed_list,
                           dielectric_function(g, bodyc, false, epsilon));
            } else {
                s.s3->init(backend.empty() ? "native" : backend, g,
                           fs::Poisson_solver_3d::Cartesian,
                           mixed_list,
                           fixed_list, epsilon);
            }
            return ready();
        }
        }
        } catch (const std::runtime_error& e) {
            give_back();
            return refuse(f, PSUM_ERR_UNSUPPORTED, std::string("the solver backend could not be built: ") + e.what());
        } catch (...) {
            // anything else is the engine's to say, as PSUM_ERR_EXCEPTION
            give_back();
            throw;
        }
        return PSUM_ERR_ARG;   // every path of the switch returns; this is for the compiler
    }

    static bool is_conductor_name(const slots& s, const char* name) {
        return name && std::find(s.conductors.begin(), s.conductors.end(), name) != s.conductors.end();
    }

    template <typename Mng>
    int bc_value(failure& f, Mng& mng, slots& s, int solver_kind, int boundary_index, double value) {
        if (solver_kind < 0 || solver_kind > PSUM_POISSON_3D)
            return refuse(f, PSUM_ERR_ARG, "solver_kind is not one of the four PSUM_POISSON_* values");
        const int dim = (solver_kind == PSUM_POISSON_1D) ? 1 : (solver_kind == PSUM_POISSON_3D) ? 3 : 2;
        if (boundary_index < 0 || boundary_index >= 2 * dim)
            return refuse(f, PSUM_ERR_ARG, "boundary_index is out of range: 0 to 2*dim - 1, in the order the faces are named");
        std::string key = value_key(dim, boundary_index);
        if (!mng.template contains<double>(key))
            return refuse(f, PSUM_ERR_NOT_FOUND, "that face takes no value: it is periodic, or the slot is not initialized");
        mng.template obj<double>(key) = value;
        return PSUM_OK;
    }

    // device flavor: device field data pointers straight into the solver
    template <typename Mng>
    int solve_d(failure& f, Mng& mng, slots& s, int solver_kind,
                const char* rho_name, const char* phi_name) {
        auto solve_dim = [&]<int Dim>() -> int {
            if (!mng.template contains<field1<Dim>>(rho_name) ||
                !mng.template contains<field1<Dim>>(phi_name))
                return refuse(f, PSUM_ERR_ARG, "there is no device field under one of the two names, of this dimension");
            auto& rho = mng.template obj<field1<Dim>>(rho_name);
            auto& phi = mng.template obj<field1<Dim>>(phi_name);
            if (s.native_forced[Dim]) {
                // degraded slot: native solves on the host — round-trip
                auto hr = rho.getContent().to_host();
                std::vector<double> hp(hr.size());
                if constexpr (Dim == 1) { if (!s.s1) return refuse(f, PSUM_ERR_ARG, "that slot is not initialized"); s.s1->solve(hp.data(), hr.data()); }
                else if constexpr (Dim == 2) { if (!s.s2) return refuse(f, PSUM_ERR_ARG, "that slot is not initialized"); s.s2->solve(hp.data(), hr.data()); }
                else { if (!s.s3) return refuse(f, PSUM_ERR_ARG, "that slot is not initialized"); s.s3->solve(hp.data(), hr.data()); }
                phi.copy(hp);
                return PSUM_OK;
            }
            if constexpr (Dim == 1) {
                if (!s.s1) return refuse(f, PSUM_ERR_ARG, "that slot is not initialized");
                s.s1->solve(phi.data(), rho.data());
            } else if constexpr (Dim == 2) {
                if (!s.s2) return refuse(f, PSUM_ERR_ARG, "that slot is not initialized");
                s.s2->solve(phi.data(), rho.data());
            } else {
                if (!s.s3) return refuse(f, PSUM_ERR_ARG, "that slot is not initialized");
                s.s3->solve(phi.data(), rho.data());
            }
            return PSUM_OK;
        };
        if (solver_kind == PSUM_POISSON_1D) return solve_dim.template operator()<1>();
        if (solver_kind == PSUM_POISSON_2D_CARTESIAN || solver_kind == PSUM_POISSON_2D_AXISYMMETRIC) return solve_dim.template operator()<2>();
        if (solver_kind == PSUM_POISSON_3D) return solve_dim.template operator()<3>();
        return refuse(f, PSUM_ERR_ARG, "solver_kind is not one of the four PSUM_POISSON_* values");
    }

    // host flavor: host field data pointers (requires a host backend)
    template <typename Mng>
    int solve_h(failure& f, Mng& mng, slots& s, int solver_kind,
                const char* rho_name, const char* phi_name) {
        auto solve_dim = [&]<int Dim>() -> int {
            if (!mng.template contains<host_field1<Dim>>(rho_name) ||
                !mng.template contains<host_field1<Dim>>(phi_name))
                return refuse(f, PSUM_ERR_ARG, "there is no host field under one of the two names, of this dimension");
            auto& rho = mng.template obj<host_field1<Dim>>(rho_name);
            auto& phi = mng.template obj<host_field1<Dim>>(phi_name);
            if constexpr (Dim == 1) {
                if (!s.s1) return refuse(f, PSUM_ERR_ARG, "that slot is not initialized");
                s.s1->solve(phi.data(), rho.data());
            } else if constexpr (Dim == 2) {
                if (!s.s2) return refuse(f, PSUM_ERR_ARG, "that slot is not initialized");
                s.s2->solve(phi.data(), rho.data());
            } else {
                if (!s.s3) return refuse(f, PSUM_ERR_ARG, "that slot is not initialized");
                s.s3->solve(phi.data(), rho.data());
            }
            return PSUM_OK;
        };
        if (solver_kind == PSUM_POISSON_1D) return solve_dim.template operator()<1>();
        if (solver_kind == PSUM_POISSON_2D_CARTESIAN || solver_kind == PSUM_POISSON_2D_AXISYMMETRIC) return solve_dim.template operator()<2>();
        if (solver_kind == PSUM_POISSON_3D) return solve_dim.template operator()<3>();
        return refuse(f, PSUM_ERR_ARG, "solver_kind is not one of the four PSUM_POISSON_* values");
    }

} // namespace poisson

} // namespace psum_runtime

#endif
