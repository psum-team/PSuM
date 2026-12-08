#ifndef PSUM_RUNTIME_STATUS_HPP
#define PSUM_RUNTIME_STATUS_HPP

#include "psum_runtime/macros.h"

typedef enum psum_status {
    PSUM_OK = 0,
    PSUM_ERR_ARG = -1,                  /* a null pointer or an out-of-range argument */
    PSUM_ERR_NOT_FOUND = -2,            /* no object under the name */
    PSUM_ERR_EXISTS = -3,               /* an identical object exists */
    PSUM_ERR_UNSUPPORTED = -4,          /* no such type in this build; also a solver backend that failed to build */
    PSUM_ERR_BACKEND = -5,              /* a linear solver backend failed: the library's backend_error */
    PSUM_ERR_OVERFLOW = -6,             /* capacity exceeded in certain device_vector */
    PSUM_ERR_IO = -7,                   /* .mas save/load failure */
    PSUM_ERR_CONFLICT_TYPE = -8,        /* same name, but the TYPE invariants of the descriptor differ */
    PSUM_ERR_CONFLICT_VALUE = -9,       /* same name and TYPE invariants, but the VALUE invariants differ */
    PSUM_ERR_EXCEPTION = -10            /* an exception of another kind got out of the library */
} psum_status;

/* the name of a code, "?" when it is none of them. Which family found a failure is not
 * worked into the code: it is said in the failure's own words, psum_error.message */
static inline const char* psum_status_name(int status) {
    switch (status) {
        case PSUM_OK: return "PSUM_OK";
        case PSUM_ERR_ARG: return "PSUM_ERR_ARG";
        case PSUM_ERR_NOT_FOUND: return "PSUM_ERR_NOT_FOUND";
        case PSUM_ERR_EXISTS: return "PSUM_ERR_EXISTS";
        case PSUM_ERR_UNSUPPORTED: return "PSUM_ERR_UNSUPPORTED";
        case PSUM_ERR_BACKEND: return "PSUM_ERR_BACKEND";
        case PSUM_ERR_OVERFLOW: return "PSUM_ERR_OVERFLOW";
        case PSUM_ERR_IO: return "PSUM_ERR_IO";
        case PSUM_ERR_CONFLICT_TYPE: return "PSUM_ERR_CONFLICT_TYPE";
        case PSUM_ERR_CONFLICT_VALUE: return "PSUM_ERR_CONFLICT_VALUE";
        case PSUM_ERR_EXCEPTION: return "PSUM_ERR_EXCEPTION";
        default: return "?";
    }
}
#endif
