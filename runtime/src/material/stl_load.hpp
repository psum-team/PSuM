#ifndef PSUM_RUNTIME_STL_LOAD_HPP
#define PSUM_RUNTIME_STL_LOAD_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <optional>
#include <string>
#include <vector>
#include "psum_runtime/psum_runtime_api.h"
#include "engine/failure.hpp"
#include <psum/particle_boundary.hpp>

namespace psum_runtime {

    namespace material {

        struct stl_with_id {
            std::vector<psum_opt_material_desc> materials;
            std::vector<psum::particle_boundary::triangle_with_id<int>> triangles;
            std::array<double, 3> lo, hi;
        };

        // makes them; nothing, the failure noted, when the descriptor or a file is wrong
        inline std::optional<stl_with_id> make_stl_with_id(failure& f, const psum_opt_particle_boundary_set_desc& d) {
            const auto fail = [&](failure::status code, const std::string& what) { f.report(code, what); return std::nullopt; };
            if (!d.stls.items || d.stls.count < 1) return fail(PSUM_ERR_ARG, "stls: at least one file");
            if (!d.materials || d.material_count < 1) return fail(PSUM_ERR_ARG, "materials: at least one");
            stl_with_id stl;
            stl.materials.assign(d.materials, d.materials + d.material_count);
            // every material as the descriptor has it, checked before any file is read: one file is one material
            std::vector<char> taken(d.stls.count, 0);
            for (const psum_opt_material_desc& m : stl.materials) {
                if (m.kind < 0 || m.kind >= PSUM_N_MATERIAL) return fail(PSUM_ERR_ARG, "kind: a PSUM_MATERIAL_* value");
                if (m.diffuse_policy != PSUM_DIFFUSE_KEEP_SPEED && m.diffuse_policy != PSUM_DIFFUSE_WALL_TEMPERATURE)
                    return fail(PSUM_ERR_ARG, "diffuse_policy: a PSUM_DIFFUSE_* value");
                if (m.stl < 0 || m.stl >= d.stls.count) return fail(PSUM_ERR_ARG, "stl: the index of a file of the set");
                if (taken[m.stl]) return fail(PSUM_ERR_ARG, "an stl file is on two materials: a file is one material, merge or split the files");
                taken[m.stl] = 1;
                if (!d.stls.items[m.stl].file) return fail(PSUM_ERR_ARG, "an stl with no file");
            }
            stl.lo = {HUGE_VAL, HUGE_VAL, HUGE_VAL};
            stl.hi = {-HUGE_VAL, -HUGE_VAL, -HUGE_VAL};
            for (size_t k = 0; k < stl.materials.size(); k++) {
                const psum_opt_stl_geometry& file = d.stls.items[stl.materials[k].stl];
                std::vector<psum::particle_boundary::geometry::triangle_data> tris;
                try {
                    tris = psum::particle_boundary::stl_loader::load(file.file);
                } catch (const std::exception&) {
                    return fail(PSUM_ERR_IO, std::string("the file '") + file.file + "': it cannot be read as STL");
                }
                const double scale = file.scale == 0.0 ? 1.0 : file.scale;
                for (auto& t : tris) {
                    double* v = &t.p1x;   // nine consecutive coordinates
                    for (int c = 0; c < 9; c++) {
                        v[c] = v[c] * scale + (file.translate ? file.translate[c % 3] : 0.0);
                        if (v[c] < stl.lo[c % 3]) stl.lo[c % 3] = v[c];
                        if (v[c] > stl.hi[c % 3]) stl.hi[c % 3] = v[c];
                    }
                    stl.triangles.push_back({t, int(k)});   // the router hands the material's number back
                }
            }
            if (stl.triangles.empty())
                return fail(PSUM_ERR_ARG, "no surface: every material set needs at least one mesh");
            return stl;
        }

        struct trigger_box {
            std::array<double, 3> lo, hi;
            std::array<int, 3> cells;
        };

        inline trigger_box box_and_cells(const stl_with_id& stl) {
            trigger_box box;
            double span[3];
            for (int c = 0; c < 3; c++) span[c] = stl.hi[c] - stl.lo[c];
            const double longest = std::max({span[0], span[1], span[2]}), pad = 0.1 * longest;
            for (int c = 0; c < 3; c++) {
                box.lo[c] = stl.lo[c] - pad;
                box.hi[c] = stl.hi[c] + pad;
                box.cells[c] = std::max(16, int(std::lround(128.0 * span[c] / longest)));
            }
            return box;
        }

    }

}

#endif
