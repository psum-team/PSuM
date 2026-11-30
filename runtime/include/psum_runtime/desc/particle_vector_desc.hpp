#ifndef PSUM_RUNTIME_PARTICLE_VECTOR_DESC_HPP
#define PSUM_RUNTIME_PARTICLE_VECTOR_DESC_HPP

/* psum_obj_particle_vector_desc: object descriptor of a particle vector */
typedef struct psum_obj_particle_vector_desc {
    const char* name;
    /* TYPE invariants */
    int dim;                     /* 1..3, of the particles it holds */
    int on_device;               /* 0: std::vector<P>, 1: device_vector<P> */
} psum_obj_particle_vector_desc;

#endif /* PSUM_RUNTIME_PARTICLE_VECTOR_DESC_HPP */
