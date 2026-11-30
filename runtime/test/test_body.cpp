#include <psum/psum.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <string>
#include <tuple>
#include <type_traits>
#include <unistd.h>   // getpid
#include <utility>
#include <vector>
#include "poisson/poisson_body.hpp"

using psum::particle_boundary::geometry::triangle_data;
using psum::particle_boundary::mesh_generator::revolve_zr_curve;
using namespace psum_runtime;

static int failures = 0;

static void expect(const char* what, bool got, bool want) {
    if (got != want) failures++;
    std::cout << what << ": got " << (got ? "true" : "false") << " want " << (want ? "true" : "false")
              << (got == want ? "" : "  FAIL") << "\n";
}

// got within rel of want, rel relative to the size of want: an absolute
// tolerance when want is small
static void expect(const char* what, double got, double want, double rel = 1e-12) {
    double scale = want < 0 ? -want : (want > 1 ? want : 1);
    const double within = rel * scale;
    bool ok = got - want < within && want - got < within;
    if (!ok) failures++;
    std::cout << what << ": got " << got << " want " << want << " within " << within << (ok ? "" : "  FAIL") << "\n";
}

// the torus: a tube of radius r around a circle of radius R
static constexpr double pi = 3.141592653589793;
static constexpr double R = 1.0, r = 0.4;
static constexpr double volume = 2.0 * pi * pi * R * r * r;          // what it encloses
static constexpr double across = R * R / 2.0 + 3.0 * r * r / 8.0;    // its second moment per volume, across the axis
static constexpr double along = r * r / 4.0;                         // ... and along the axis

static constexpr double reach = R + r + 0.24;
static constexpr int cells = 100;

static std::vector<triangle_data> torus(int sides) {
    std::vector<std::pair<double, double>> profile;   // (z, r) along the profile
    for (int k = 0; k < sides; k++) {
        const double a = 2.0 * pi * k / sides;
        profile.emplace_back(r * std::sin(a), R + r * std::cos(a));
    }
    profile.push_back(profile.front());
    return revolve_zr_curve(profile, sides);
}

static double faceted_volume(int sides) {
    const double ratio = double(sides) / (2.0 * pi) * std::sin(2.0 * pi / sides);
    return volume * ratio * ratio;
}

using matrix = std::array<std::array<double, 3>, 3>;

// the mesh with every vertex, and every normal with it, turned by `turn`
static std::vector<triangle_data> turned_mesh(std::vector<triangle_data> triangles, const matrix& turn) {
    for (auto& t : triangles) {
        double* v = &t.p1x;   // twelve numbers in a row: three vertices, then the normal
        for (int k = 0; k < 4; k++) {
            const std::array<double, 3> p{v[3 * k], v[3 * k + 1], v[3 * k + 2]};
            for (int c = 0; c < 3; c++) v[3 * k + c] = turn[c][0] * p[0] + turn[c][1] * p[1] + turn[c][2] * p[2];
        }
    }
    return triangles;
}

static void write_ascii_stl(const std::string& path, const std::vector<triangle_data>& triangles) {
    std::ofstream f(path);
    f << std::setprecision(17) << "solid probe\n";
    for (const auto& t : triangles)
        f << " facet normal " << t.nx << " " << t.ny << " " << t.nz << "\n"
          << "  outer loop\n"
          << "   vertex " << t.p1x << " " << t.p1y << " " << t.p1z << "\n"
          << "   vertex " << t.p2x << " " << t.p2y << " " << t.p2z << "\n"
          << "   vertex " << t.p3x << " " << t.p3y << " " << t.p3z << "\n"
          << "  endloop\n"
          << " endfacet\n";
    f << "endsolid probe\n";
}

static poisson_body from_stl(const std::vector<triangle_data>& triangles, const char* name,
                             const std::array<double, 3>& move) {
    const std::string file = std::string("/tmp/psum_test_body_") + name + "_" + std::to_string(getpid()) + ".stl";
    write_ascii_stl(file, triangles);
    poisson_body body;
    body.load(file, 1.0, move);
    std::remove(file.c_str());
    return body;
}


template <int Dim>
struct tally {
    long inside = 0;
    std::array<double, Dim> centre{};
    std::array<double, Dim * (Dim + 1) / 2> second{};
    double stands_for = 1.0;
};

// the lattice point of index `i`, moved by `off`, in fractions of a cell
template <int Dim, class Index>
static std::array<double, Dim> lattice_point(const psum::field::simple_grid<Dim>& grid, const Index& index,
                                             const std::type_identity_t<std::array<double, Dim>>& off) {
    const auto& lower = grid.get_lower_bounds();
    const auto& delta = grid.get_deltas();
    std::array<double, Dim> p;
    for (int c = 0; c < Dim; c++) p[c] = lower[c] + (index.indices[c] + off[c]) * delta[c];
    return p;
}

template <int Dim>
static tally<Dim> tallied(const psum::field::simple_grid<Dim>& grid, const std::vector<unsigned char>& flags,
                          const std::type_identity_t<std::array<double, Dim>>& off) {
    const auto& delta = grid.get_deltas();
    tally<Dim> t;
    for (int c = 0; c < Dim; c++) t.stands_for *= delta[c];
    std::array<double, Dim> sum{};
    std::array<double, Dim * (Dim + 1) / 2> product{};
    for (size_t i = 0; i < flags.size(); i++) {
        if (!flags[i]) continue;
        const std::array<double, Dim> p = lattice_point(grid, grid.i2n(i), off);
        for (int c = 0; c < Dim; c++) sum[c] += p[c];
        int q = 0;
        for (int c = 0; c < Dim; c++)
            for (int d = c; d < Dim; d++) product[q++] += p[c] * p[d];
        t.inside++;
    }
    for (int c = 0; c < Dim; c++) t.centre[c] = t.inside ? sum[c] / double(t.inside) : 0.0;
    int q = 0;
    for (int c = 0; c < Dim; c++)
        for (int d = c; d < Dim; d++) {
            t.second[q] = product[q] - sum[c] * sum[d] / double(t.inside);
            q++;
        }
    return t;
}


template <int Dim>
struct reading {
    tally<Dim> at_nodes, at_faces;
    long differ = 0;
};

template <int Dim>
static reading<Dim> read(const psum::field::simple_grid<Dim>& grid, const poisson_body_view& view) {
    const std::array<double, Dim> none{};
    std::array<double, Dim> half;
    half.fill(0.5);
    std::vector<unsigned char> flags[2];
    mark_nodes(grid, view, none, flags[0]);
    mark_nodes(grid, view, half, flags[1]);
    reading<Dim> x;
    x.at_nodes = tallied(grid, flags[0], none);
    x.at_faces = tallied(grid, flags[1], half);
    for (int k = 0; k < 2; k++) {
        const std::array<double, Dim>& off = k == 0 ? none : half;
        for (size_t i = 0; i < flags[k].size(); i++)
            x.differ += (flags[k][i] != 0) != std::apply(view, lattice_point(grid, grid.i2n(i), off));
    }
    return x;
}

static long volume_probes(const char* name, const poisson_body& body, const std::array<double, 3>& centre,
                          const std::array<double, 3>& axis) {
    std::vector<double> low(3), high(3);
    for (int c = 0; c < 3; c++) {
        low[c] = centre[c] - reach;
        high[c] = centre[c] + reach;
    }
    const psum::field::simple_grid<3> grid(low, high, {cells, cells, cells});
    const reading<3> x = read(grid, poisson_body_view{&body});
    const tally<3>& t = x.at_nodes;
    const std::string n = name;
    std::cout << n << ": " << body.size() << " triangles, " << t.inside << " of " << (cells + 1) * (cells + 1) * (cells + 1)
              << " lattice points inside\n";
    expect((n + ": volume").c_str(), t.inside * t.stands_for, volume, 0.01);
    double off = 0.0;
    for (int c = 0; c < 3; c++) off = std::hypot(off, t.centre[c] - centre[c]);
    expect((n + ": centroid, off the centre by").c_str(), off, 0.0, grid.get_deltas()[0] / 40);
    // the six second moments of a torus of axis `axis`: across * delta + (along - across) * axis axis^T,
    // per volume. Their errors are taken relative to the largest of them
    double worst = 0.0;
    int q = 0;
    for (int c = 0; c < 3; c++)
        for (int d = c; d < 3; d++) {
            const double want = volume * ((c == d ? across : 0.0) + (along - across) * axis[c] * axis[d]);
            worst = std::max(worst, std::fabs(t.second[q] * t.stands_for - want));
            q++;
        }
    expect((n + ": second moments, worst error of the six relative to the largest").c_str(), worst, 0.0,
           0.01 * volume * across);
    expect((n + ": volume at the face midpoints").c_str(), x.at_faces.inside * x.at_faces.stands_for, volume, 0.01);
    expect((n + ": point by point against the scanline, lattice points that differ").c_str(), double(x.differ), 0.0);
    return t.inside;
}

// a 2d lattice: the inside count is the area and the mean of the inside
// points the centroid, against what is given
static void area_probes(const char* name, const psum::field::simple_grid<2>& grid, const poisson_body_view& view,
                        double area, const std::array<double, 2>& centre) {
    const reading<2> x = read(grid, view);
    const std::string n = name;
    std::cout << n << ": " << x.at_nodes.inside << " of " << (cells + 1) * (cells + 1) << " lattice points inside\n";
    expect((n + ": area").c_str(), x.at_nodes.inside * x.at_nodes.stands_for, area, 0.01);
    expect((n + ": centroid, off the centre by").c_str(),
           std::hypot(x.at_nodes.centre[0] - centre[0], x.at_nodes.centre[1] - centre[1]), 0.0, grid.get_deltas()[0] / 40);
    expect((n + ": area at the face midpoints").c_str(), x.at_faces.inside * x.at_faces.stands_for, area, 0.01);
    expect((n + ": point by point against the scanline, lattice points that differ").c_str(), double(x.differ), 0.0);
}

// the volume the solver's count gives on a lattice of `n` cells to a side
// about the origin, the lattice off by `off` per axis
static double lattice_volume(const poisson_body& body, int n, const std::array<double, 3>& off) {
    const std::vector<double> low(3, -reach), high(3, reach);
    const psum::field::simple_grid<3> grid(low, high, {n, n, n});
    std::vector<unsigned char> flags;
    mark_nodes(grid, poisson_body_view{&body}, off, flags);
    long inside = 0;
    for (unsigned char f : flags) inside += f;
    const double d = grid.get_deltas()[0];
    return double(inside) * d * d * d;
}

int main() {
    const std::vector<triangle_data> made = torus(128);
    // a turn by 0.7 about y, then by 1.1 about z: no axis here is one the
    // lattice is special to
    const double b = 0.7, g = 1.1;
    const matrix turn = {{{std::cos(g) * std::cos(b), -std::sin(g), std::cos(g) * std::sin(b)},
                          {std::sin(g) * std::cos(b), std::cos(g), std::sin(g) * std::sin(b)},
                          {-std::sin(b), 0.0, std::cos(b)}}};
    // a quarter turn about y, then 0.42 about z: the axis of the torus, z,
    // ends up level, and the ring lies in a vertical plane that no axis of
    // the lattice is special to
    const double t = 0.42;
    const matrix on_its_side = {{{0.0, -std::sin(t), std::cos(t)}, {0.0, std::cos(t), std::sin(t)}, {-1.0, 0.0, 0.0}}};
    const std::array<double, 3> none{0.0, 0.0, 0.0}, shift{3.3, -1.7, 0.9};
    const std::array<double, 3> z_axis{0.0, 0.0, 1.0}, turned_axis{turn[0][2], turn[1][2], turn[2][2]};

    // as made: the centre at the origin, the axis along z
    const poisson_body as_made = from_stl(made, "made", none);
    expect("as made: closed after the STL round trip", as_made.closed(), true);
    const long made_count = volume_probes("as made", as_made, none, z_axis);

    {   // turned about its centre: the same volume and centroid, the spread turned with the body
        const poisson_body body = from_stl(turned_mesh(made, turn), "turned", none);
        expect("turned: closed after the STL round trip", body.closed(), true);
        volume_probes("turned", body, none, turned_axis);
    }
    // moved off the origin: the same STL, placed by a translation; the lattice
    // is moved along with the body, so the count is the same to the point
    const poisson_body moved = from_stl(made, "made", shift);
    const long moved_count = volume_probes("moved", moved, shift, z_axis);
    expect("moved: inside count with the lattice moved along, against as made", double(moved_count), double(made_count));

    {   // the two ways a 2d grid reads a body, on the square of the 3d lattice seen from above
        const std::vector<double> low{shift[0] - reach, shift[1] - reach}, high{shift[0] + reach, shift[1] + reach};
        const psum::field::simple_grid<2> grid(low, high, {cells, cells});
        // the slice at the plane z = z0, on the moved torus: an annulus of
        // radii R +- sqrt(r^2 - (z0 - cz)^2) about the centre
        const double dz[2] = {0.0, 0.24};
        const char* const where[2] = {"through the middle of the tube", "0.24 above the middle"};
        for (int k = 0; k < 2; k++) {
            const double s = std::sqrt(r * r - dz[k] * dz[k]);
            const std::string n = std::string("slice ") + where[k];
            area_probes(n.c_str(), grid, poisson_body_view{&moved, false, body_slice, shift[2] + dz[k]}, 4.0 * pi * R * s,
                        {shift[0], shift[1]});
        }

        const poisson_body sideways = from_stl(turned_mesh(made, on_its_side), "sideways", shift);
        area_probes("projection", grid, poisson_body_view{&sideways, false, body_project, 0.0}, 4.0 * R * r + pi * r * r,
                    {shift[0], shift[1]});
    }

    {   // how the error of the count converges
        const int meshes = 4, levels = 3, placements = 16;
        const int sides_of[meshes] = {16, 32, 64, 128}, cells_of[levels] = {25, 50, 100};
        const double golden[3] = {std::sqrt(2.0) - 1.0, std::sqrt(3.0) - 1.0, std::sqrt(5.0) - 2.0};
        double mean[meshes][levels] = {}, spread[meshes][levels] = {};
        for (int a = 0; a < meshes; a++) {
            const poisson_body body(torus(sides_of[a]));
            const double own = faceted_volume(sides_of[a]);
            for (int b = 0; b < levels; b++) {
                for (int k = 0; k < placements; k++) {
                    std::array<double, 3> off;
                    for (int c = 0; c < 3; c++) off[c] = k * golden[c] - std::floor(k * golden[c]);
                    const double v = lattice_volume(body, cells_of[b], off);
                    mean[a][b] += (v - volume) / volume;
                    spread[a][b] += std::pow((v - own) / own, 2.0);
                }
                mean[a][b] = 100.0 * mean[a][b] / placements;
                spread[a][b] = 100.0 * std::sqrt(spread[a][b] / placements);
            }
        }
        std::cout << std::setprecision(4) << "convergence, in %: rows the facets of the mesh, columns the cells to a side; in each "
                     "cell the mean error against the torus and, after a slash, the spread of the placements against the "
                     "volume of the mesh itself\n";
        for (int a = 0; a < meshes; a++) {
            std::cout << "   " << std::setw(3) << sides_of[a] << " sides, " << std::setw(5) << 2 * sides_of[a] * sides_of[a] << " triangles:";
            for (int b = 0; b < levels; b++) std::cout << "   " << std::setw(8) << cells_of[b] << " cells " << std::setw(8) << mean[a][b] << " / " << std::setw(7) << spread[a][b];
            std::cout << "\n";
        }
        std::cout << std::setprecision(6);
        for (int a = 0; a + 1 < meshes; a++) {
            const std::string n = std::string("convergence, facets ") + std::to_string(sides_of[a]) + " to " + std::to_string(sides_of[a + 1]) +
                                  " sides: error against the torus relative to the coarser mesh";
            expect(n.c_str(), std::fabs(mean[a + 1][levels - 1]) / std::fabs(mean[a][levels - 1]), 0.0, 0.5);
        }
        for (int b = 1; b < levels; b++) {
            const std::string n = std::string("convergence, points ") + std::to_string(cells_of[0]) + " to " + std::to_string(cells_of[b]) +
                                  " cells to a side: spread relative";
            expect(n.c_str(), spread[meshes - 1][b] / spread[meshes - 1][0], 0.0, 0.5);
        }
    }

    if (failures) { std::cout << "test_body: " << failures << " FAILURES\n"; return 1; }
    std::cout << "positive: 6 probe groups executed\n";
    return 0;
}
