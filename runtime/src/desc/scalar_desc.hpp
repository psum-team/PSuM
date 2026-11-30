#ifndef PSUM_RUNTIME_SCALAR_DESC_HPP
#define PSUM_RUNTIME_SCALAR_DESC_HPP

#include <stddef.h>   /* size_t */
#include <stdint.h>   /* the fixed-width integers */

/* Scalar kinds are just the scalar types available in mas files.  */
enum { PSUM_SCALAR_DOUBLE = 0, PSUM_SCALAR_FLOAT = 1, PSUM_SCALAR_INT = 2,
       PSUM_SCALAR_INT64 = 3, PSUM_SCALAR_UINT64 = 4, PSUM_SCALAR_UINT32 = 5,
       PSUM_SCALAR_INT16 = 6, PSUM_SCALAR_UINT16 = 7, PSUM_SCALAR_INT8 = 8, 
       PSUM_SCALAR_UINT8 = 9, PSUM_SCALAR_BOOL = 10, PSUM_SCALAR_CHAR = 11 };

typedef struct psum_obj_scalar_desc {
    const char* name;
    /* TYPE invariant */
    int kind;                    /* PSUM_SCALAR_* */
} psum_obj_scalar_desc;

/* psum_scalar_value: the value of a scalar, whichever kind it is. 
 * The member of its kind holds it psum_engine_scalar_get leaves every other member 0. */
typedef union psum_scalar_value {
    double f64;
    float f32;
    int64_t i64;
    uint64_t u64;
    int32_t i32;
    uint32_t u32;
    int16_t i16;
    uint16_t u16;
    int8_t i8;
    uint8_t u8;
    int b;
    char c;
} psum_scalar_value;

#endif /* PSUM_RUNTIME_SCALAR_DESC_HPP */
