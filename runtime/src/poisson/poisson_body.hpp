#ifndef PSUM_RUNTIME_POISSON_BODY_HPP
#define PSUM_RUNTIME_POISSON_BODY_HPP

// poisson_body: a closed triangle mesh (STL) as the Poisson solvers take it
// for geometry. A point is inside when a ray cast from it crosses the
// surface an odd number of times. That answer needs a closed mesh, every
// edge in an even number of facets: copies of a facet are folded away at
// load, and closed() tells what is left. Host only.

#include <psum/psum.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace psum_runtime {

    using triangle_t = psum::particle_boundary::geometry::triangle_data;

    inline constexpr double edge_tol = 1e-9;

    // how a 2d cartesian grid reads a body
    enum body_mapping : int { body_slice = 0, body_project = 1 };

    inline std::array<double, 3> unit_vector(double a, double b, double c) {
        double n = std::sqrt(a * a + b * b + c * c);
        return {a / n, b / n, c / n};
    }

    // test directions, aligned with neither the axes nor each other
    inline const std::array<std::array<double, 3>, 3> ray_dirs = {{
        unit_vector(0.9360937269185981, 0.6760690575472918, 0.4449403197960468),
        unit_vector(0.4936173805421316, 0.9489630362530204, 0.3995362232600631),
        unit_vector(0.8831648352386641, 0.2441241085214199, 0.5295309410650735)
    }};

    // ray o + t*d against one triangle. 
    inline bool ray_triangle(const double* o, const double* d, const triangle_t& t,
                             double& t_hit, double& u, double& v) {
        double e1[3] = {t.p2x - t.p1x, t.p2y - t.p1y, t.p2z - t.p1z};
        double e2[3] = {t.p3x - t.p1x, t.p3y - t.p1y, t.p3z - t.p1z};
        double h[3] = {d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]};
        double a = e1[0] * h[0] + e1[1] * h[1] + e1[2] * h[2];
        double scale = std::sqrt((e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]) *
                                 (e2[0] * e2[0] + e2[1] * e2[1] + e2[2] * e2[2]));
        // written to also reject a degenerate triangle (scale 0) and NaN
        if (!(std::fabs(a) > 1e-9 * scale)) return false;
        double f = 1.0 / a;
        double s[3] = {o[0] - t.p1x, o[1] - t.p1y, o[2] - t.p1z};
        u = f * (s[0] * h[0] + s[1] * h[1] + s[2] * h[2]);
        double q[3] = {s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0]};
        v = f * (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]);
        t_hit = f * (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]);
        return !(u < 0.0 || u > 1.0 || v < 0.0 || u + v > 1.0);
    }

    // a plane intersection inside the triangle, within edge_tol of its edge
    inline bool on_an_edge(double u, double v) {
        return u < edge_tol || v < edge_tol || u + v > 1.0 - edge_tol;
    }
    // a plane intersection just outside the triangle: closer than edge_tol
    // to its edge, so which side of the edge it falls on is rounding noise
    inline bool past_an_edge(double u, double v) {
        return u > -edge_tol && v > -edge_tol && u + v < 1.0 + edge_tol;
    }

    // a closed triangle mesh
    class poisson_body {
    public:
        // bounds of the mesh, as given
        std::array<double, 3> box_min = {0.0, 0.0, 0.0};
        std::array<double, 3> box_max = {0.0, 0.0, 0.0};

        poisson_body() = default;
        poisson_body(std::vector<triangle_t> triangles) { set_triangles(std::move(triangles)); }

        // replaces the mesh and rebuilds the lookup structure
        void set_triangles(std::vector<triangle_t> triangles) {
            triangles_ = std::move(triangles);
            cells_.clear();
            ids_.clear();
            res_ = {1, 1, 1};
            open_edges_ = 0;
            copies_ = 0;
            if (triangles_.empty()) {
                box_min = box_max = {0.0, 0.0, 0.0};
                tol_ = 0.0;
                return;
            }
            std::array<double, 3> lo, hi;
            box_of_triangles(lo, hi);
            double diag = 0.0;
            for (int c = 0; c < 3; c++) diag = std::hypot(diag, hi[c] - lo[c]);
            tol_ = 1e-9 * diag;
            // triangles thinner than the surface tolerance carry nothing: the
            // collapsed ones (two coincident vertices) and the hairline ones
            // rounding leaves behind, say along the axis of a body of revolution
            triangles_.erase(std::remove_if(triangles_.begin(), triangles_.end(),
                                             [&](const triangle_t& t) { return height(t) <= tol_; }),
                             triangles_.end());
            if (triangles_.empty()) {
                box_min = box_max = {0.0, 0.0, 0.0};
                tol_ = 0.0;
                return;
            }
            box_of_triangles(lo, hi);
            // vertices closer than a millionth of the mesh are one vertex
            const std::vector<uint32_t> vertex = number_vertices(lo, 1000.0 * tol_);
            fold_copies(vertex);
            if (triangles_.empty()) {
                box_min = box_max = {0.0, 0.0, 0.0};
                tol_ = 0.0;
                return;
            }
            box_of_triangles(lo, hi);
            box_min = lo;
            box_max = hi;
            // the bucket box is padded so that points on the surface sit
            // strictly inside it
            const double pad = (diag > 0.0 ? 1e-6 * diag : 1.0);
            std::array<double, 3> ext;
            for (int c = 0; c < 3; c++) ext[c] = hi[c] - lo[c] + 2.0 * pad;
            // about one bucket per triangle, shaped like the box
            const double fill = std::cbrt(double(triangles_.size()) / (ext[0] * ext[1] * ext[2]));
            long long total = 1;
            for (int c = 0; c < 3; c++) {
                res_[c] = std::max(1, int(fill * ext[c] + 0.5));
                total *= res_[c];
            }
            const long long cap = 4 << 20;
            if (total > cap) {
                const double shrink = std::cbrt(double(cap) / double(total));
                for (int c = 0; c < 3; c++) res_[c] = std::max(1, int(res_[c] * shrink));
            }
            // the walls between the buckets sit an irrational part of a cell off
            // the wall of the box (the box keeps its size). A facet of the mesh in
            // the middle of a symmetric box would else lie on a wall exactly, with
            // an even count of buckets: it is filed on one side of that wall, and
            // a hit on it, rounded, is looked for on the other
            constexpr double off = 0.6180339887498949;   // (sqrt(5) - 1) / 2
            for (int c = 0; c < 3; c++) {
                cell_[c] = ext[c] / (res_[c] - off);
                origin_[c] = lo[c] - pad - off * cell_[c];
            }

            // every triangle goes into each bucket its bounds overlap; the
            // exactness is left to the intersection test
            const size_t n_buckets = size_t(res_[0]) * size_t(res_[1]) * size_t(res_[2]);
            cells_.assign(n_buckets + 1, 0);
            std::vector<std::array<int, 6>> span(triangles_.size());
            for (size_t i = 0; i < triangles_.size(); i++) {
                triangle_box(triangles_[i], lo, hi);
                for (int c = 0; c < 3; c++) {
                    span[i][2 * c] = bucket(c, lo[c]);
                    span[i][2 * c + 1] = bucket(c, hi[c]);
                }
                for (int a = span[i][0]; a <= span[i][1]; a++)
                    for (int b = span[i][2]; b <= span[i][3]; b++)
                        for (int d = span[i][4]; d <= span[i][5]; d++)
                            cells_[linear(a, b, d) + 1]++;
            }
            for (size_t b = 0; b < n_buckets; b++) cells_[b + 1] += cells_[b];
            ids_.resize(cells_[n_buckets]);
            std::vector<int> cursor = cells_;
            for (size_t i = 0; i < triangles_.size(); i++) {
                for (int a = span[i][0]; a <= span[i][1]; a++)
                    for (int b = span[i][2]; b <= span[i][3]; b++)
                        for (int d = span[i][4]; d <= span[i][5]; d++)
                            ids_[size_t(cursor[linear(a, b, d)]++)] = int(i);
            }
        }

        // loads an ascii or binary STL; every vertex becomes
        // vertex * scale + translate, a scale of 0 being 1
        void load(const std::string& file, double scale = 1.0,
                  const std::array<double, 3>& translate = {0.0, 0.0, 0.0}) {
            if (scale == 0.0) scale = 1.0;   // a descriptor that leaves it out
            std::vector<triangle_t> triangles = psum::particle_boundary::stl_loader::load(file);
            for (auto& t : triangles) {
                double* v = &t.p1x;   // nine consecutive coordinates
                for (int k = 0; k < 9; k++) v[k] = v[k] * scale + translate[k % 3];
            }
            set_triangles(std::move(triangles));
        }

        size_t size() const { return triangles_.size(); }
        const std::vector<triangle_t>& triangles() const { return triangles_; }

        // the mesh audit: edges that belong to an odd number of facets,
        // which the crossing parity cannot answer for (one facet: the rim
        // of a hole; three: the foot of a fin). None means closed
        long open_edges() const { return open_edges_; }
        bool closed() const { return open_edges_ == 0; }

        // facets folded away at load as copies or as shared faces, see fold_copies
        size_t copies_folded() const { return copies_; }
        // bucket counts of the lookup structure, one per axis
        const std::array<int, 3>& buckets() const { return res_; }

        // true if the point is inside the mesh or on its surface
        bool contains(double x, double y, double z) const {
            if (triangles_.empty()) return false;
            const double o[3] = {x, y, z};
            if (out_of_reach(o)) return false;
            bool inside = false;
            for (const auto& d : ray_dirs) {
                int crossings = 0;
                bool on_surface = false, grazing = false;
                walk(o, d.data(), [&](double t, double u, double v, bool in) {
                    if (!in) {
                        // an intersection this close to the triangle, right at
                        // the query point, is the surface under a vertex or an
                        // edge of the mesh
                        if (t <= tol_) on_surface = true;
                        grazing = true;
                        return;
                    }
                    if (t <= tol_) on_surface = true;
                    else crossings++;
                    if (on_an_edge(u, v)) grazing = true;
                });
                if (on_surface) return true;
                inside = (crossings % 2) == 1;
                if (!grazing) return inside;
            }
            return inside;   // every direction grazed an edge: best effort
        }

        // true if the vertical line through (x, y) meets the mesh, i.e.
        // (x, y) lies in the projection of the body onto the xy plane
        bool contains_line(double x, double y) const {
            if (triangles_.empty()) return false;
            if (x < box_min[0] - tol_ || x > box_max[0] + tol_ ||
                y < box_min[1] - tol_ || y > box_max[1] + tol_) return false;
            // the ray runs up the column (x, y), from below the box
            const double o[3] = {x, y, origin_[2]};
            const double d[3] = {0.0, 0.0, 1.0};
            int crossings = 0;
            walk(o, d, [&](double t, double, double, bool in) {
                if (in && t > tol_) crossings++;
            });
            return crossings >= 2;
        }

        // inside flags of the points p0 + i*di + j*dj + m*dm (i < ni, j < nj,
        // m < nm), written to i*si + j*sj + m*sm. dm is parallel to one
        // axis: the points of one (i, j) line are all classified from a
        // single ray cast along that axis, so a lattice costs time per
        // line rather than per point
        void mark_lines(const double* p0, const double* di, const double* dj, const double* dm,
                        int ni, int nj, int nm, size_t si, size_t sj, size_t sm,
                        unsigned char* inside) const {
            for (int i = 0; i < ni; i++)
                for (int j = 0; j < nj; j++)
                    for (int m = 0; m < nm; m++)
                        inside[size_t(i) * si + size_t(j) * sj + size_t(m) * sm] = 0;
            if (triangles_.empty()) return;
            int axis = 0;
            for (int c = 1; c < 3; c++)
                if (std::fabs(dm[c]) > std::fabs(dm[axis])) axis = c;
            const int u = (axis + 1) % 3, v = (axis + 2) % 3;
            const int step = (dm[axis] >= 0.0) ? 1 : -1;
            double o[3], d[3] = {0.0, 0.0, 0.0};
            d[axis] = 1.0;
            std::vector<double> hits;
            for (int i = 0; i < ni; i++)
                for (int j = 0; j < nj; j++) {
                    unsigned char* out = inside + size_t(i) * si + size_t(j) * sj;
                    double a[3];
                    for (int c = 0; c < 3; c++) a[c] = p0[c] + i * di[c] + j * dj[c];
                    if (a[u] < box_min[u] - tol_ || a[u] > box_max[u] + tol_ ||
                        a[v] < box_min[v] - tol_ || a[v] > box_max[v] + tol_) continue;
                    for (int c = 0; c < 3; c++) o[c] = a[c];
                    o[axis] = origin_[axis];   // from below the box, up the line
                    bool grazing = false;
                    hits.clear();
                    walk(o, d, [&](double t, double u, double v, bool in) {
                        if (!in || on_an_edge(u, v)) grazing = true;
                        if (in) hits.push_back(t);
                    });
                    if (grazing) {
                        // the line threads an edge or a corner of the mesh:
                        // the generic rays decide, point by point
                        for (int m = 0; m < nm; m++)
                            out[size_t(m) * sm] =
                                contains(a[0] + m * dm[0], a[1] + m * dm[1], a[2] + m * dm[2]) ? 1 : 0;
                        continue;
                    }
                    std::sort(hits.begin(), hits.end());
                    size_t crossed = 0;
                    bool parity = false;
                    for (int q = 0; q < nm; q++) {
                        const int m = (step > 0) ? q : nm - 1 - q;
                        const double t = a[axis] + m * dm[axis] - origin_[axis];
                        while (crossed < hits.size() && hits[crossed] < t - tol_) {
                            parity = !parity;
                            crossed++;
                        }
                        // a point within tolerance of a crossing lies on the surface
                        out[size_t(m) * sm] =
                            (crossed < hits.size() && hits[crossed] <= t + tol_) ? 1 : (parity ? 1 : 0);
                    }
                }
        }

        // inside flags of the columns p0 + i*di + j*dj (i < ni, j < nj),
        // written to i*si + j*sj: a column is inside when the vertical line
        // through it meets the mesh, i.e. (x, y) lies in its shadow. di and
        // dj are parallel to x and y
        void mark_projection(const double* p0, const double* di, const double* dj,
                             int ni, int nj, size_t si, size_t sj, unsigned char* inside) const {
            for (int i = 0; i < ni; i++)
                for (int j = 0; j < nj; j++) inside[size_t(i) * si + size_t(j) * sj] = 0;
            if (triangles_.empty()) return;
            std::vector<int> seen(triangles_.size(), -1);
            std::vector<std::pair<double, double>> spans, merged;
            for (int j = 0; j < nj; j++) {
                const double y = p0[1] + j * dj[1];
                if (y < box_min[1] - tol_ || y > box_max[1] + tol_) continue;
                const int row = bucket(1, y);
                spans.clear();
                // the x range the mesh covers where the plane y cuts it:
                // one segment per triangle touching this bucket row
                for (int a = 0; a < res_[0]; a++)
                    for (int d = 0; d < res_[2]; d++) {
                        const size_t c0 = linear(a, row, d);
                        for (int p = cells_[c0]; p < cells_[c0 + 1]; p++) {
                            const int id = ids_[size_t(p)];
                            if (seen[size_t(id)] == j) continue;
                            seen[size_t(id)] = j;
                            const triangle_t& t = triangles_[size_t(id)];
                            const double ys[3] = {t.p1y - y, t.p2y - y, t.p3y - y};
                            const double xs[3] = {t.p1x, t.p2x, t.p3x};
                            double lo = std::numeric_limits<double>::max(), hi = -std::numeric_limits<double>::max();
                            for (int k = 0; k < 3; k++)
                                if (std::fabs(ys[k]) <= tol_) {
                                    lo = std::min(lo, xs[k]);
                                    hi = std::max(hi, xs[k]);
                                }
                            for (int k = 0; k < 3; k++) {
                                const int l = (k + 1) % 3;
                                if ((ys[k] > tol_ && ys[l] < -tol_) || (ys[k] < -tol_ && ys[l] > tol_)) {
                                    const double s = ys[k] / (ys[k] - ys[l]);
                                    const double x = xs[k] + s * (xs[l] - xs[k]);
                                    lo = std::min(lo, x);
                                    hi = std::max(hi, x);
                                }
                            }
                            if (lo <= hi) spans.emplace_back(lo, hi);
                        }
                    }
                if (spans.empty()) continue;
                std::sort(spans.begin(), spans.end());
                merged.clear();
                for (const auto& s : spans) {
                    if (!merged.empty() && s.first <= merged.back().second + tol_)
                        merged.back().second = std::max(merged.back().second, s.second);
                    else
                        merged.push_back(s);
                }
                size_t m = 0;
                for (int i = 0; i < ni; i++) {
                    const double x = p0[0] + i * di[0];
                    while (m < merged.size() && merged[m].second < x - tol_) m++;
                    inside[size_t(i) * si + size_t(j) * sj] =
                        (m < merged.size() && merged[m].first <= x + tol_) ? 1 : 0;
                }
            }
        }

    private:
        std::vector<triangle_t> triangles_;
        // uniform buckets over the padded box; ids_[cells_[c] .. cells_[c+1])
        // are the triangles overlapping bucket c
        std::array<int, 3> res_ = {1, 1, 1};
        std::array<double, 3> origin_ = {0.0, 0.0, 0.0};
        std::array<double, 3> cell_ = {1.0, 1.0, 1.0};
        std::vector<int> cells_;
        std::vector<int> ids_;
        // "on the surface" distance, relative to the size of the mesh
        double tol_ = 0.0;
        // the audit, see closed()
        long open_edges_ = 0;
        size_t copies_ = 0;

        static uint64_t mix64(uint64_t x) {
            x ^= x >> 33;
            x *= 0xff51afd7ed558ccdULL;
            x ^= x >> 33;
            x *= 0xc4ceb9fe1a85ec53ULL;
            x ^= x >> 33;
            return x;
        }

        // numbers the vertices, three per facet in facet order: vertices closer than `weld` to an earlier one are that vertex. 
        std::vector<uint32_t> number_vertices(const std::array<double, 3>& lo, double weld) const {
            constexpr uint32_t none = 0xffffffffu;
            struct Cell {
                std::array<int, 3> index;
                uint32_t first;   // of the vertices of the cell, a chain
            };
            std::vector<Cell> table(1u << 12, Cell{{0, 0, 0}, none});
            std::vector<std::array<double, 3>> place;
            std::vector<uint32_t> next;
            auto cell_of = [&](const std::array<int, 3>& c) -> Cell& {
                uint64_t h = 0x9e3779b97f4a7c15ULL;
                for (int a = 0; a < 3; a++) h = mix64(h ^ uint64_t(uint32_t(c[a])));
                size_t i = size_t(h) & (table.size() - 1);
                while (table[i].first != none && table[i].index != c) i = (i + 1) & (table.size() - 1);
                return table[i];
            };
            auto widen = [&]() {
                std::vector<Cell> old;
                old.swap(table);
                table.assign(old.size() * 2, Cell{{0, 0, 0}, none});
                for (const Cell& c : old)
                    if (c.first != none) cell_of(c.index) = c;
            };
            std::vector<uint32_t> number(3 * triangles_.size());
            const double side = 4.0 * weld;
            for (size_t i = 0; i < number.size(); i++) {
                const double* p = &triangles_[i / 3].p1x + 3 * (i % 3);
                std::array<int, 3> c, lean = {0, 0, 0};
                bool sane = true;
                for (int a = 0; a < 3; a++) {
                    const double u = (p[a] - lo[a]) / side;
                    sane = sane && std::isfinite(u) && std::fabs(u) < 2.0e9;
                    const double fl = sane ? std::floor(u) : 0.0;
                    c[a] = int(fl);
                    const double f = u - fl;
                    lean[a] = (f < 0.25) ? -1 : ((f > 0.75) ? 1 : 0);
                }
                uint32_t found = none;
                double best = weld * weld;
                if (sane)
                    for (int dk : {0, lean[2]})
                        for (int dj : {0, lean[1]})
                            for (int di : {0, lean[0]})
                                for (uint32_t id = cell_of({c[0] + di, c[1] + dj, c[2] + dk}).first; id != none;
                                     id = next[id]) {
                                    double d2 = 0.0;
                                    for (int a = 0; a < 3; a++) d2 += (p[a] - place[id][a]) * (p[a] - place[id][a]);
                                    if (d2 <= best) {
                                        best = d2;
                                        found = id;
                                    }
                                }
                if (found == none) {
                    found = uint32_t(place.size());
                    place.push_back({p[0], p[1], p[2]});
                    next.push_back(none);
                    if (place.size() > table.size() / 2) widen();
                    Cell& home = cell_of(c);
                    home.index = c;
                    next[found] = home.first;
                    home.first = found;
                }
                number[i] = found;
            }
            return number;
        }

        // the edges of facet `i` as sorted vertex pairs, each with the way
        // the facet walks it (0 from the lower vertex, 1 from the higher);
        // an edge that is not one, both ends the same vertex, is left out
        template <typename F>
        void add_edges(F&& add, const std::vector<uint32_t>& vertex, size_t i) const {
            for (int k = 0; k < 3; k++) {
                const uint32_t a = vertex[3 * i + k], b = vertex[3 * i + (k + 1) % 3];
                if (a == b) continue;
                if (a < b)
                    add(a, b, uint32_t(0));
                else
                    add(b, a, uint32_t(1));
            }
        }

        // facets with the same three vertices are crossed together by every
        // ray, so the parity sees their sum. The same way around is a copy
        // of one facet, export noise: in a mesh oriented facet by facet one
        // is kept. The other way around is two solids meeting at a face,
        // which is no surface of their union: both go. A mesh with facets
        // turned against their neighbours cannot tell the two apart and
        // keeps the sum, as it was. Tells the open edges of what is left
        void fold_copies(const std::vector<uint32_t>& vertex) {
            const size_t n = triangles_.size();
            // an edge walked the same way by every facet on it: a facet
            // turned against its neighbours (a copy of a facet walks as its
            // original does, and leaves the other way in use)
            std::vector<std::array<uint32_t, 3>> walked;
            walked.reserve(3 * n);
            auto collect = [&](uint32_t a, uint32_t b, uint32_t way) { walked.push_back({a, b, way}); };
            for (size_t i = 0; i < n; i++) add_edges(collect, vertex, i);
            std::sort(walked.begin(), walked.end());
            bool turned = false;
            for (size_t i = 0; i < walked.size() && !turned;) {
                size_t j = i;
                while (j < walked.size() && walked[j][0] == walked[i][0] && walked[j][1] == walked[i][1]) j++;
                turned = (j - i >= 2) && (walked[i][2] == walked[j - 1][2]);
                i = j;
            }
            // the facets as sorted vertex triples, with the way around
            // (a cyclic order of the triple is one way) and their place
            std::vector<std::array<uint32_t, 5>> f(n);
            for (size_t i = 0; i < n; i++) {
                const uint32_t a = vertex[3 * i], b = vertex[3 * i + 1], c = vertex[3 * i + 2];
                const bool round = (a < b && b < c) || (b < c && c < a) || (c < a && a < b);
                f[i] = {a, b, c, (a == b || b == c || a == c) ? uint32_t(2) : uint32_t(round ? 0 : 1), uint32_t(i)};
                std::sort(f[i].begin(), f[i].begin() + 3);
            }
            std::sort(f.begin(), f.end());
            std::vector<triangle_t> kept;
            kept.reserve(n);
            walked.clear();
            for (size_t i = 0; i < n;) {
                size_t j = i;
                while (j < n && f[j][0] == f[i][0] && f[j][1] == f[i][1] && f[j][2] == f[i][2]) j++;
                size_t same = 0;
                while (same < j - i && f[i + same][3] == f[i][3]) same++;
                const long sum = long(same) - long(j - i - same);   // one way around less the other
                const size_t keep = (!turned && f[i][3] != 2) ? ((sum != 0) ? 1 : 0) : (j - i) % 2;
                for (size_t q = 0; q < keep; q++) {
                    add_edges(collect, vertex, f[i][4]);
                    kept.push_back(triangles_[f[i][4]]);
                }
                copies_ += (j - i) - keep;
                i = j;
            }
            triangles_.swap(kept);
            // what is left must have every edge in an even number of facets
            std::sort(walked.begin(), walked.end());
            open_edges_ = 0;
            for (size_t i = 0; i < walked.size();) {
                size_t j = i;
                while (j < walked.size() && walked[j][0] == walked[i][0] && walked[j][1] == walked[i][1]) j++;
                open_edges_ += long((j - i) % 2);
                i = j;
            }
        }

        void box_of_triangles(std::array<double, 3>& lo, std::array<double, 3>& hi) const {
            triangle_box(triangles_[0], lo, hi);
            std::array<double, 3> tlo, thi;
            for (size_t i = 1; i < triangles_.size(); i++) {
                triangle_box(triangles_[i], tlo, thi);
                for (int c = 0; c < 3; c++) {
                    lo[c] = std::min(lo[c], tlo[c]);
                    hi[c] = std::max(hi[c], thi[c]);
                }
            }
        }
        static void triangle_box(const triangle_t& t, std::array<double, 3>& lo, std::array<double, 3>& hi) {
            const double* v = &t.p1x;   // nine consecutive coordinates
            for (int c = 0; c < 3; c++) lo[c] = hi[c] = v[c];
            for (int k = 1; k < 3; k++)
                for (int c = 0; c < 3; c++) {
                    lo[c] = std::min(lo[c], v[3 * k + c]);
                    hi[c] = std::max(hi[c], v[3 * k + c]);
                }
        }
        // the smallest height of a triangle: twice its area over its
        // longest side, 0 when a side is
        static double height(const triangle_t& t) {
            const double* v = &t.p1x;
            double e1[3], e2[3], e3[3], longest2 = 0.0;
            for (int c = 0; c < 3; c++) {
                e1[c] = v[3 + c] - v[c];
                e2[c] = v[6 + c] - v[3 + c];
                e3[c] = v[c] - v[6 + c];
            }
            for (const double* e : {e1, e2, e3})
                longest2 = std::max(longest2, e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
            if (!(longest2 > 0.0)) return 0.0;
            const double cx = e1[1] * e3[2] - e1[2] * e3[1];
            const double cy = e1[2] * e3[0] - e1[0] * e3[2];
            const double cz = e1[0] * e3[1] - e1[1] * e3[0];
            return std::sqrt(cx * cx + cy * cy + cz * cz) / std::sqrt(longest2);   // |e1 x e3| is twice the area
        }

        // bucket holding v, off the table when v is outside the bucket box
        int locate(int axis, double v) const {
            return int(std::floor((v - origin_[axis]) / cell_[axis]));
        }
        int bucket(int axis, double v) const {
            return std::clamp(locate(axis, v), 0, res_[axis] - 1);
        }
        size_t linear(int i, int j, int k) const {
            return (size_t(i) * size_t(res_[1]) + size_t(j)) * size_t(res_[2]) + size_t(k);
        }
        bool out_of_reach(const double* p) const {
            for (int c = 0; c < 3; c++)
                if (p[c] < box_min[c] - tol_ || p[c] > box_max[c] + tol_) return true;
            return false;
        }

        // reports every intersection of the ray o + t*d for t > -tol_,
        // each exactly once: an intersection belongs to the bucket holding
        // its hit point, which the walk passes through. `in` tells whether
        // it lies inside its triangle; one within edge_tol outside is
        // reported as well, for the caller to treat as grazing
        template <typename F>
        void walk(const double* o, const double* d, F&& hit) const {
            // the ray up to the wall of the bucket box and a box diagonal
            // beyond, in cells from the corner of the box: the grid
            // traversal of the core then walks the cells of the ray in order
            // (the cells are laid out as the buckets are). Cells differ in
            // size from axis to axis, so the end point is converted axis by
            // axis: it has to sit on the ray
            double a[3], b[3], leave = std::numeric_limits<double>::infinity(), span = 0.0;
            for (int c = 0; c < 3; c++) {
                a[c] = (o[c] - origin_[c]) / cell_[c];
                span += box_max[c] - box_min[c];
                if (d[c] > 0.0) leave = std::min(leave, (origin_[c] + res_[c] * cell_[c] - o[c]) / d[c]);
                else if (d[c] < 0.0) leave = std::min(leave, (origin_[c] - o[c]) / d[c]);
            }
            for (int c = 0; c < 3; c++) b[c] = a[c] + (leave + span) * d[c] / cell_[c];
            namespace g = psum::particle_boundary::geometry;
            g::trace_to_idxs_state state;
            const int first = g::trace_to_idxs_begin(res_[0], res_[1], res_[2], a[0], a[1], a[2], b[0], b[1], b[2], state);
            for (int c0 = first; g::trace_to_idxs_valid(state); c0 = g::trace_to_idxs_next(state)) {
                const int i = c0 / (res_[1] * res_[2]), j = (c0 / res_[2]) % res_[1];
                for (int p = cells_[c0]; p < cells_[c0 + 1]; p++) {
                    double t, u, v;
                    const bool in = ray_triangle(o, d, triangles_[size_t(ids_[size_t(p)])], t, u, v);
                    if (!in && !past_an_edge(u, v)) continue;   // a clear miss
                    if (!(t >= -tol_)) continue;
                    // a hit off the bucket box (a nearly parallel face)
                    // has no bucket and is dropped
                    bool here = true;
                    if (t > tol_)
                        here = locate(0, o[0] + t * d[0]) == i && locate(1, o[1] + t * d[1]) == j &&
                                locate(2, o[2] + t * d[2]) == c0 % res_[2];
                    if (here) hit(t, u, v, in);
                }
            }
        }
    };

    struct poisson_body_view {
        const poisson_body* body = nullptr;
        bool cylindrical = false;
        int mapping = body_slice;
        double slice_z = 0.0;

        template <typename... Coords>
        bool operator()(Coords... coords) const {
            if (!body) return false;
            const double p[] = {double(coords)..., 0.0};
            if constexpr (sizeof...(coords) == 3) {
                return body->contains(p[0], p[1], p[2]);
            } else if constexpr (sizeof...(coords) == 2) {
                if (cylindrical) return body->contains(p[1], 0.0, p[0]);
                if (mapping == body_project) return body->contains_line(p[0], p[1]);
                return body->contains(p[0], p[1], slice_z);
            } else {
                static_assert(sizeof...(coords) == 3 || sizeof...(coords) == 2,
                              "a body is read through two or three coordinates: the 1d slot takes none");
                return false;
            }
        }
    };

    // inside flags of the nodes of `grid`, in node order (n2i), read through
    // `view`; `shift` moves every sample point by that fraction of a cell,
    // per axis (half a cell on one axis gives the face midpoints where the
    // solvers sample epsilon). One ray per line of nodes, so a large grid
    // costs time per line rather than per node.
    template <int Dim>
    void mark_nodes(const psum::field::simple_grid<Dim>& grid, const poisson_body_view& view,
                    std::type_identity_t<std::array<double, Dim>> shift,
                    std::vector<unsigned char>& inside) {
        if (!view.body) {
            inside.assign(grid.contentSize(psum::field::var_loc::nodeCentered), 0);
            return;
        }
        const auto& lower = grid.get_lower_bounds();
        const auto& delta = grid.get_deltas();
        if constexpr (Dim == 3) {
            // lines of constant (x, y) along z
            const double p0[3] = {lower[0] + shift[0] * delta[0], lower[1] + shift[1] * delta[1],
                                  lower[2] + shift[2] * delta[2]};
            const double dx[3] = {delta[0], 0.0, 0.0}, dy[3] = {0.0, delta[1], 0.0};
            const double dz[3] = {0.0, 0.0, delta[2]};
            const int n0 = grid.template numCells<0>() + 1, n1 = grid.template numCells<1>() + 1;
            const int n2 = grid.template numCells<2>() + 1;
            inside.assign(size_t(n0) * n1 * n2, 0);
            view.body->mark_lines(p0, dx, dy, dz, n0, n1, n2, size_t(n1) * n2, size_t(n2), 1, inside.data());
        } else if constexpr (Dim == 2) {
            const int n0 = grid.template numCells<0>() + 1, n1 = grid.template numCells<1>() + 1;
            inside.assign(size_t(n0) * n1, 0);
            const double a0 = lower[0] + shift[0] * delta[0], a1 = lower[1] + shift[1] * delta[1];
            const double dx[3] = {delta[0], 0.0, 0.0}, dy[3] = {0.0, delta[1], 0.0};
            const double none[3] = {0.0, 0.0, 0.0};
            if (view.cylindrical) {
                // (z, r) -> (r, 0, z): lines of constant r along z
                const double p0[3] = {a1, 0.0, a0}, dr[3] = {delta[1], 0.0, 0.0};
                const double dz[3] = {0.0, 0.0, delta[0]};
                view.body->mark_lines(p0, dr, none, dz, n1, 1, n0, 1, 0, size_t(n1), inside.data());
            } else if (view.mapping == body_project) {
                const double p0[3] = {a0, a1, 0.0};
                view.body->mark_projection(p0, dx, dy, n0, n1, size_t(n1), 1, inside.data());
            } else {
                // the slice at z = slice_z: lines of constant y along x
                const double p0[3] = {a0, a1, view.slice_z};
                view.body->mark_lines(p0, dy, none, dx, n1, 1, n0, 1, 0, size_t(n1), inside.data());
            }
        } else {
            static_assert(Dim == 3 || Dim == 2,
                          "the nodes of a body are marked on a 2d or a 3d grid: the 1d slot takes none");
        }
    }

} // namespace psum_runtime

#endif
