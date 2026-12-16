#ifndef PSUM_RUNTIME_PARTICLE_VECTOR_DESC_HPP
#define PSUM_RUNTIME_PARTICLE_VECTOR_DESC_HPP

#include <stddef.h>   /* size_t */
#include <stdint.h>   /* uint32_t */

/* psum_obj_particle_vector_desc: object descriptor of a particle vector */
typedef struct psum_obj_particle_vector_desc {
    const char* name;
    /* TYPE invariants */
    int dim;                     /* 1..3, of the particles it holds */
    int on_device;               /* 0: std::vector<P>, 1: device_vector<P> */
} psum_obj_particle_vector_desc;

/* read-back struct of arrays. Count and dim are always filled, an array when it is not NULL (all NULL: the
 * shape only). The last four are only for a universe that binds those properties; NULL otherwise */
typedef struct psum_particles_export {
    size_t count;                /* filled by the runtime */
    int dim;                     /* filled by the runtime */
    double* pos;                 /* dim*count doubles, or NULL */
    double* vel;                 /* dim*count doubles, or NULL */
    double* mass;                /* count doubles, or NULL */
    double* charge;              /* count doubles, or NULL */
    double* weight;              /* count doubles, or NULL */
    uint32_t* random_seed;       /* count values, or NULL */
} psum_particles_export;

/* Corresponding struct for importing particles */
typedef struct psum_particles_import {
    size_t count;
    int dim;                     /* 0: infer from target; non-zero: must match */
    const double* pos;           /* dim*count doubles */
    const double* vel;           /* dim*count doubles */
    const double* mass;
    const double* charge;
    const double* weight;
    const uint32_t* random_seed;
} psum_particles_import;

#endif /* PSUM_RUNTIME_PARTICLE_VECTOR_DESC_HPP */
