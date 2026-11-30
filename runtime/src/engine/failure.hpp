#ifndef PSUM_RUNTIME_FAILURE_HPP
#define PSUM_RUNTIME_FAILURE_HPP

#include "psum_runtime/status.hpp"
#include <string>
#include <utility>
#include <vector>

namespace psum_runtime {

    // What the engine holds while one of its calls runs
    // The code of the failure found deepest in the call, and the notes written on its way out. 
    struct failure {
        using status = psum_status;
        status code = PSUM_OK;
        std::vector<std::string> notes;

        void clear() {
            code = PSUM_OK;
            notes.clear();
        }
        
        status report(status err_code, const std::string& note) {
            if (code == PSUM_OK) {
                code = err_code;
            } else {
                notes.push_back(std::string("+ error code has been COVERED: ") + psum_status_name(code));
                code = err_code;
            }
            notes.push_back(note);
            return err_code;
        }
        
        // a note on the failure on its way out
        status note(const std::string& what) {
            notes.push_back(what);
            return code;
        }
        // the notes as one text, the first one first
        std::string text() const {
            std::string t;
            for (const std::string& n : notes) {
                if (!t.empty()) t += "; ";
                t += n;
            }
            return t;
        }
    };

} // namespace psum_runtime
#endif
