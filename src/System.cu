#include <random>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <math_constants.h>
#include <cub/block/block_reduce.cuh>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "System.h"

namespace {
    //########################################################################################################
    // Checks the result of a CUDA operation and throws an exception if it failed.
    //
    // Parameters:
    //   p_error: The CUDA error code to check.
    //   p_expression: The string representation of the CUDA expression.
    //   p_file: The file in which the CUDA expression is located.
    //   p_line: The line number of the CUDA expression.
    //########################################################################################################
    inline void cuda_check(cudaError_t p_error, const char* p_expression, const char* p_file, int p_line) {
        if(p_error != cudaSuccess) {
            throw std::runtime_error(
                std::string(p_file) + ":" + std::to_string(p_line)
                + ": " + p_expression + ": " + cudaGetErrorString(p_error)
            );
        }
    }

    //########################################################################################################
    // Macro for checking the result of a CUDA operation.
    //########################################################################################################
    #define CUDA_CHECK(expression) \
    cuda_check((expression), #expression, __FILE__, __LINE__)

    //########################################################################################################
    // Initializes the state array with random values.
    //
    // Parameters:
    //   p_width: The width of the cell grid.
    //   p_size: The linear size of the velocity distribution.
    //   p_state: The state array to initialize.
    //   p_seed: The random seed.
    //########################################################################################################
    __global__ void k_initialize_state(const int p_width, const int p_size, float* p_state, unsigned long long p_seed) {
        const int k = threadIdx.x;
        const int l = threadIdx.y;
        const int size_2 = p_size/2;
        const int u = k - size_2;
        const int v = l - size_2;
        if(u*u + v*v >= size_2*size_2) {
            return; // cap the velocities
        }
        const int i = blockIdx.x;
        const int j = blockIdx.y;
        const int i_ = i + size_2;
        const int j_ = j + size_2;
        const int size_sq = p_size*p_size;
        const int width_pad = p_width + 2*size_2;
        const int ijkl = size_sq*(width_pad*j_ + i_) + p_size*l + k;
        curandStatePhilox4_32_10_t rng;
        curand_init(p_seed, ijkl, 0, &rng);
        p_state[ijkl] = curand_uniform(&rng);
    }

    //########################################################################################################
    // Initializes the random number generators for each cell.
    //
    // Parameters:
    //   p_width: The width of the cell grid.
    //   p_height: The height of the cell grid.
    //   p_rngs: The array of random number generators to initialize.
    //   p_seed: The random seed.
    //########################################################################################################
    __global__ void k_initialize_rngs(
        const int p_width,
        const int p_height,
        curandStatePhilox4_32_10_t* p_rngs,
        const unsigned long long p_seed
    ) {
        const int ij = blockDim.x*blockIdx.x + threadIdx.x;
        const int size = p_width*p_height;
        if (ij < size) {
            curand_init(p_seed, ij, 0, &p_rngs[ij]);
        }
    }

    //########################################################################################################
    // Updates the output arrays (density and velocity) for each cell.
    //
    // Parameters:
    //   p_width: The width of the cell grid.
    //   p_size: The linear size of the velocity distribution.
    //   p_state: The state array containing the velocity distributions.
    //   p_d: The output per-cell mean density.
    //   p_u: The output per-cell mean velocity x-component.
    //   p_v: The output per-cell mean velocity y-component.
    //########################################################################################################
    __global__ void k_update_output(
        const int p_width,
        const int p_size,
        float* p_state,
        float* p_d,
        float* p_u,
        float* p_v
    ) {
        const int i = blockIdx.x;
        const int j = blockIdx.y;
        const int size_2 = p_size/2;
        const int i_ = i + size_2;
        const int j_ = j + size_2;
        const int size_sq = p_size*p_size;
        float sd = 0.0f;
        float su = 0.0f;
        float sv = 0.0f;
        for (int kl = threadIdx.x; kl < size_sq; kl += blockDim.x) {
            const int k = kl%p_size;
            const int l = kl/p_size;
            const int u = k - size_2;
            const int v = l - size_2;
            if (u*u + v*v < size_2*size_2) {
                const int width_pad = p_width + 2*size_2;
                const int ijkl = size_sq*(width_pad*j_ + i_) + p_size*l + k;
                const float d = p_state[ijkl];
                sd += d;
                su += d*u;
                sv += d*v;
            }
        }
        using Reduce = cub::BlockReduce<float, 128>;
        __shared__ Reduce::TempStorage temp;
        const float d_sum = Reduce(temp).Sum(sd);
        __syncthreads();
        const float u_sum = Reduce(temp).Sum(su);
        __syncthreads();
        const float v_sum = Reduce(temp).Sum(sv);
        if (threadIdx.x == 0) {
            const int ij = p_width*j + i;
            p_d[ij] = d_sum;
            p_u[ij] = d_sum > 0.0f ? u_sum/d_sum : 0.0f;
            p_v[ij] = d_sum > 0.0f ? v_sum/d_sum : 0.0f;
        }
    }

    //########################################################################################################
    // Copies the wall data from the input array to the padded wall array.
    //
    // Parameters:
    //   p_width: The width of the wall array.
    //   p_height: The height of the wall array.
    //   p_wall_in: The input wall array.
    //   p_wall: The output padded wall array.
    //########################################################################################################
    __global__ void k_copy_wall(const int p_width, const int p_height, const float* p_wall_in, float* p_wall) {
        const int i = blockDim.x*blockIdx.x + threadIdx.x;
        const int j = blockDim.y*blockIdx.y + threadIdx.y;
        if(i >= p_width || j >= p_height) return;
        const int ij = p_width*j + i;
        const int ij_ = (p_width + 2)*(j + 1) + (i + 1);
        p_wall[ij_] = p_wall_in[ij];
    }

    //########################################################################################################
    // Updates the periodic halo cells of the padded wall array.
    //
    // Parameters:
    //   p_width: The width of the wall array.
    //   p_height: The height of the wall array.
    //   p_wall: The padded wall array.
    //########################################################################################################
    __global__ void k_update_boundaries_wall(const int p_width, const int p_height, float* p_wall) {
        const int i = blockDim.x*blockIdx.x + threadIdx.x;
        const int j = blockDim.y*blockIdx.y + threadIdx.y;
        if(i >= p_width || j >= p_height) return;
        const int ij_ = (p_width + 2)*(j + 1) + (i + 1);
        if(i == 0) {
            p_wall[ij_ + p_width] = p_wall[ij_];
        }
        else if(i == p_width - 1) {
            p_wall[ij_ - p_width] = p_wall[ij_];
        }
        if(j == 0) {
            p_wall[ij_ + (p_width + 2)*p_height] = p_wall[ij_];
        }
        else if(j == p_height - 1) {
            p_wall[ij_ - (p_width + 2)*p_height] = p_wall[ij_];
        }
    }

    //########################################################################################################
    // Block-wise reduction for computing means of the state array within a block.
    //########################################################################################################
    template <int t_size>
    using reduce = cub::BlockReduce<float, t_size, cub::BLOCK_REDUCE_WARP_REDUCTIONS, t_size>;

    //########################################################################################################
    // Reduces the state array within a block to compute local mean density and velocity.
    //
    // Parameters:
    // - p_width: Width of the state array.
    // - p_size: Size of the velocity distribution.
    // - p_state: The state array.
    // - p_d_mean: The output per-cell mean density.
    //   p_u_mean: The output per-cell mean velocity x-component.
    //   p_v_mean: The output per-cell mean velocity y-component.
    //########################################################################################################
    template <int t_size>
    __device__ __forceinline__
    void k_reduce_means(const int p_width, const int p_size, float* p_state, float& p_d_mean, float& p_u_mean, float& p_v_mean) {
        const int k = threadIdx.x;
        const int l = threadIdx.y;
        const int size_2 = p_size/2;
        const int u = k - size_2;
        const int v = l - size_2;
        const int size_sq = p_size*p_size;
        const int width_pad = p_width + 2*size_2;
        const int i_ = blockIdx.x + size_2;
        const int j_ = blockIdx.y + size_2;
        const int ijkl = size_sq*(width_pad*j_ + i_) + p_size*l + k;
        const float d = p_state[ijkl];
        const bool inside = u*u + v*v < size_2*size_2;
        float s = inside ? d : 0.0f;
        float su = inside ? d*u : 0.0f;
        float sv = inside ? d*v : 0.0f;
        s = reduce<t_size>().Sum(s);
        __syncthreads();
        su = reduce<t_size>().Sum(su);
        __syncthreads();
        sv = reduce<t_size>().Sum(sv);
        if(threadIdx.x == 0 && threadIdx.y == 0) {
            p_d_mean = s;
            p_u_mean = s != 0.0f ? su/s : 0.0f;
            p_v_mean = s != 0.0f ? sv/s : 0.0f;
        }
        __syncthreads();
    }

    //########################################################################################################
    // Interpolates the velocity distribution using bilinear interpolation.
    //
    // Parameters:
    // - p_width: Width of the state array.
    // - p_size: Size of the velocity distribution.
    // - p_state: The state array.
    // - p_i_: The x-coordinate of the cell.
    // - p_j_: The y-coordinate of the cell.
    // - p_u: The velocity x-coordinate.
    // - p_v: The velocity y-coordinate.
    // Returns:
    // - The interpolated density at the given velocity.
    //########################################################################################################
    __device__ __forceinline__
    float k_interpolate(
        const int p_width,
        const int p_size,
        const float* p_state,
        const int p_i_,
        const int p_j_,
        const float p_u,
        const float p_v
    ) {
        const int size_2 = p_size/2;
        const int size_sq = p_size*p_size;
        const int width_pad = p_width + 2*size_2;
        const float k = p_u + size_2;
        const float l = p_v + size_2;
        const int k0 = static_cast<int>(floorf(k));
        const int l0 = static_cast<int>(floorf(l));
        const int k1 = k0 + 1;
        const int l1 = l0 + 1;
        const float dx = k - k0;
        const float dy = l - l0;

        const auto sample = [&](const int p_k, const int p_l) {
            const int u = p_k - size_2;
            const int v = p_l - size_2;
            if(p_k < 0 || p_k >= p_size || p_l < 0 || p_l >= p_size || u*u + v*v >= size_2*size_2) {
                return 0.0f;
            }
            const int ijkl = size_sq*(width_pad*p_j_ + p_i_) + p_size*p_l + p_k;
            return p_state[ijkl];
        };

        const float d00 = sample(k0, l0);
        const float d10 = sample(k1, l0);
        const float d01 = sample(k0, l1);
        const float d11 = sample(k1, l1);
        return (1.0f - dx)*(1.0f - dy)*d00 + dx*(1.0f - dy)*d10 + (1.0f - dx)*dy*d01 + dx*dy*d11;
    }

    //########################################################################################################
    // Performs the interaction step for the simulation. Here, the boids
    //   1. try to match their velocities with their peers within the cell (the velocity distribution is
    //   shrunk down in velocity space about the mean velocity),
    //   2. pursue the goal velocity (the velocity distribution is translated radially and proportionally
    //   to the difference of the mean velocity from the goal velocity),
    //   3. incorporate random perturbations (the velocity distribution is translated by a small random
    // step in velocity),
    //   4. steer away from the soft walls (the velocity distribution is translated in reverse gradient
    //direction).
    // The resulting distributions are capped and renormalized to retain the total mass. If all mass in a
    // cell is lost, it is reassigned to zero velocity.
    //
    // Parameters:
    // - p_width: Width of the state array.
    // - p_size: Size of the velocity distribution.
    // - p_state: The state array.
    // - p_wall: The wall array.
    // - p_rngs: The array of random number generator states.
    //########################################################################################################
    template <int t_size>
    __global__ void k_interact(const int p_width, const int p_size, float* p_state, float* p_wall, curandStatePhilox4_32_10_t* p_rngs) {
        const int k = threadIdx.x;
        const int l = threadIdx.y;
        const int size_2 = p_size/2;
        const int u = k - size_2;
        const int v = l - size_2;
        const int i = blockIdx.x;
        const int j = blockIdx.y;
        const int i_ = i + size_2;
        const int j_ = j + size_2;
        const int size_sq = p_size*p_size;
        const int width_pad = p_width + 2*size_2;
        const int ijkl = size_sq*(width_pad*j_ + i_) + p_size*l + k;

        // compute local mass and mean velocity
        __shared__ float m_mean;
        __shared__ float u_mean;
        __shared__ float v_mean;
        k_reduce_means<t_size>(p_width, p_size, p_state, m_mean, u_mean, v_mean);
        if(m_mean == 0.0f) {
            return;
        }

        // sample random step
        __shared__ float u_rand;
        __shared__ float v_rand;
        if(threadIdx.x == 0 && threadIdx.y == 0) {
            const int ij = p_width*j + i;
            curandStatePhilox4_32_10_t& rng = p_rngs[ij];
            const float angle = 2.0f*CUDART_PI_F*curand_uniform(&rng);
            const float magnitude = 0.5*fabsf(curand_normal(&rng));
            u_rand = magnitude * cosf(angle);
            v_rand = magnitude * sinf(angle);
        }
        __syncthreads();

        // transform velocity distribution:
        // - shrink with mean velocity as center
        // - apply uniform translation to whole distribution:
        //   - translate radially toward goal velocity (step proportional to distance of mean velocity from goal velocity)
        //   - translate by random step
        //   - translate by wall gradient
        
        // u_dst = c_shrink*(u_src - u_mean) + u_mean + c_trans*(vel_goal/|u_mean| - 1)*u_mean + u_rand + u_wall
        // u_src = (u_dst + (c_shrink - 1 - c_trans*(vel_goal/|u_mean| - 1))*u_mean - u_rand - u_wall)/c_shrink
        // u_src = (u_dst + c_temp*u_mean - u_rand - u_wall)/c_shrink

        float d = 0.0f;
        if(u*u + v*v < size_2*size_2) {
            const int ij_ = (p_width + 2)*(j + 1) + (i + 1);
            const float c_shrink = 0.75f;
            const float c_trans = 0.25f;
            const float vel_goal = CUDART_PI_F;
            const float vel_mean_abs = sqrtf(u_mean*u_mean + v_mean*v_mean);
            const float c_temp = vel_mean_abs == 0.0f ? 0.0f : c_shrink - 1.0f - c_trans*(vel_goal/vel_mean_abs - 1.0f);
            const float _c_shrink = 1.0f/c_shrink;
            const float u_wall = 0.5f*(p_wall[ij_ + 1] - p_wall[ij_ - 1]);
            const float v_wall = 0.5f*(p_wall[ij_ + (p_width + 2)] - p_wall[ij_ - (p_width + 2)]);
            const float u_src = (u + c_temp*u_mean - u_rand + u_wall)*_c_shrink;
            const float v_src = (v + c_temp*v_mean - v_rand + v_wall)*_c_shrink;
            d = k_interpolate(p_width, p_size, p_state, i_, j_, u_src, v_src);
        }
        __syncthreads();
        p_state[ijkl] = d;

        // normalize density to conserve mass (interpolation and capping result in loss)
        const float m_prev = m_mean;
        __syncthreads();
        k_reduce_means<t_size>(p_width, p_size, p_state, m_mean, u_mean, v_mean);
        if(m_mean > 0.0f) {
            p_state[ijkl] = (p_state[ijkl]/m_mean)*m_prev;
        }
        else {
            // all mass was lost --> set m_prev to zero velocity component
            if(k == 0 && l == 0) {
                p_state[ijkl + (p_size + 1)*size_2] = m_prev;
            }
        }
    }

    //########################################################################################################
    // Updates the periodic halo cells of the padded state array.
    //
    // Parameters:
    //   p_width  - width of the state array
    //   p_height - height of the state array
    //   p_size   - size of the velocity space
    //   p_state  - pointer to the state array
    //########################################################################################################
    __global__ void k_update_boundaries(const int p_width, const int p_height, const int p_size, float* p_state) {
        const int i = blockIdx.x;
        const int j = blockIdx.y;
        const int size_2 = p_size/2;
        if(i >= size_2 && i < p_width - size_2 && j >= size_2 && j < p_height - size_2) {
            return;
        }
        const int k = threadIdx.x;
        const int l = threadIdx.y;
        const int u = k - size_2;
        const int v = l - size_2;
        if(u*u + v*v >= size_2*size_2) {
            return;
        }
        const int i_src = i + size_2;
        const int j_src = j + size_2;
        const int i_dst = i_src + (i < size_2 ? p_width : (i >= p_width - size_2 ? -p_width : 0));
        const int j_dst = j_src + (j < size_2 ? p_height : (j >= p_height - size_2 ? -p_height : 0));
        const int size_sq = p_size*p_size;
        const int width_pad = p_width + 2*size_2;
        const int ijkl_src = size_sq*(width_pad*j_src + i_src) + p_size*l + k;
        int ijkl_dst = size_sq*(width_pad*j_dst + i_dst) + p_size*l + k;
        p_state[ijkl_dst] = p_state[ijkl_src];
        if(i_dst != i_src && j_dst != j_src) {
            ijkl_dst = size_sq*(width_pad*j_src + i_dst) + p_size*l + k;
            p_state[ijkl_dst] = p_state[ijkl_src];
            ijkl_dst = size_sq*(width_pad*j_dst + i_src) + p_size*l + k;
            p_state[ijkl_dst] = p_state[ijkl_src];
        }
    }

    //########################################################################################################
    // Performs the transport step for the simulation. Density is transported to neighboring cells based
    // on the corresponding discrete velocities.
    //
    // Parameters:
    //   p_width  - Width of the state array.
    //   p_size   - Size of the velocity space.
    //   p_state  - The current state array.
    //   p_state_ - The updated state array.
    //########################################################################################################
    __global__ void k_transport(const int p_width, const int p_size, float* p_state, float* p_state_) {
        const int k = threadIdx.x;
        const int l = threadIdx.y;
        const int size_2 = p_size/2;
        const int u = k - size_2;
        const int v = l - size_2;
        if(u*u + v*v >= size_2*size_2) {
            return;
        }
        const int i = blockIdx.x;
        const int j = blockIdx.y;
        const int i_ = i + size_2;
        const int j_ = j + size_2;
        const int i_src = i_ - u;
        const int j_src = j_ - v;
        const int size_sq = p_size*p_size;
        const int width_pad = p_width + 2*size_2;
        const int ijkl = size_sq*(width_pad*j_ + i_) + p_size*l + k;
        const int ijkl_src = size_sq*(width_pad*j_src + i_src) + p_size*l + k;
        p_state_[ijkl] = p_state[ijkl_src];
    }
}   // namespace

//########################################################################################################
// Constructor for the System class. Initializes the simulation state and allocates device memory.
//
// Parameters:
//   p_width  - Width of the simulation grid.
//   p_height - Height of the simulation grid.
//   p_size   - Size of the velocity space. Must be odd.
//########################################################################################################
System::System(const int p_width, const int p_height, const int p_size)
    :
    m_width(p_width),
    m_height(p_height),
    m_size(p_size),
    m_d_out(m_width*m_height),
    m_u_out(m_width*m_height),
    m_v_out(m_width*m_height)
{
    if(p_size%2 == 0) {
        throw std::invalid_argument("System::System: p_size must be odd.");
    }

    const int size_sq = m_size*m_size;
    // padded dimensions
    const int width_pad = m_width + m_size/2*2;
    const int height_pad = m_height + m_size/2*2;

    try {
        CUDA_CHECK(cudaMalloc(&m_state, width_pad*height_pad*size_sq*sizeof(float)));
        CUDA_CHECK(cudaMalloc(&m_state_, width_pad*height_pad*size_sq*sizeof(float)));
        CUDA_CHECK(cudaMalloc(&m_wall, (m_width + 2)*(m_height + 2)*sizeof(float)));
        CUDA_CHECK(cudaMalloc(&m_wall_in, m_width*m_height*sizeof(float)));
        CUDA_CHECK(cudaMalloc(&m_d, m_width*m_height*sizeof(float)));
        CUDA_CHECK(cudaMalloc(&m_u, m_width*m_height*sizeof(float)));
        CUDA_CHECK(cudaMalloc(&m_v, m_width*m_height*sizeof(float)));
        CUDA_CHECK(cudaMalloc(&m_rngs, m_width*m_height*sizeof(curandStatePhilox4_32_10_t)));

        CUDA_CHECK(cudaMemset(m_state, 0, width_pad*height_pad*size_sq*sizeof(float)));
        CUDA_CHECK(cudaMemset(m_state_, 0, width_pad*height_pad*size_sq*sizeof(float)));
        CUDA_CHECK(cudaMemset(m_wall, 0, (m_width + 2)*(m_height + 2)*sizeof(float)));
        CUDA_CHECK(cudaMemset(m_wall_in, 0, m_width*m_height*sizeof(float)));
        CUDA_CHECK(cudaMemset(m_d, 0, m_width*m_height*sizeof(float)));
        CUDA_CHECK(cudaMemset(m_u, 0, m_width*m_height*sizeof(float)));
        CUDA_CHECK(cudaMemset(m_v, 0, m_width*m_height*sizeof(float)));

        dim3 grid(m_width, m_height);
        dim3 block(m_size, m_size);
        std::random_device rd;
        unsigned long long seed = rd();

        k_initialize_state<<<grid, block>>>(m_width, m_size, m_state, seed);
        CUDA_CHECK(cudaGetLastError());
        const int threads = 256;
        dim3 grid_rng((m_width*m_height + threads - 1)/threads);
        k_initialize_rngs<<<grid_rng, threads>>>(m_width, m_height, m_rngs, seed);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(0));
    } catch(...) {
        free_device_memory();
        throw;
    }
}

//####################################################################################################
// Gets the flag indicating whether output is requested.
//
// Returns the flag indicating whether output is requested.
//####################################################################################################
Flag& System::get_flag_output_requested() {
    return m_flag_output_requested;
}

//####################################################################################################
// Gets the flag indicating whether output is ready.
//
// Returns the flag indicating whether output is ready.
//####################################################################################################
Flag& System::get_flag_output_ready() {
    return m_flag_output_ready;
}

//####################################################################################################
// Gets the flag indicating whether input is available.
//
// Returns the flag indicating whether input is available.
//####################################################################################################
Flag& System::get_flag_input_available() {
    return m_flag_input_available;
}

//####################################################################################################
// Gets the flag indicating whether pause is requested.
//
// Returns the flag indicating whether pause is requested.
//####################################################################################################
Flag& System::get_flag_pause_requested() {
    return m_flag_pause_requested;
}

//####################################################################################################
// Gets the flag indicating whether stop is requested.
//
// Returns the flag indicating whether stop is requested.
//####################################################################################################
Flag& System::get_flag_stop_requested() {
    return m_flag_stop_requested;
}

//####################################################################################################
// Gets the density output.
//
// Returns the density output.
//####################################################################################################
const std::vector<float>& System::get_density() const {
    return m_d_out;
}

//####################################################################################################
// Gets the velocity output (u and v components).
//
// Returns a pair of vectors containing the u and v velocity components.
//####################################################################################################
std::pair<const std::vector<float>&, const std::vector<float>&> System::get_uv() const {
    return {m_u_out, m_v_out};
}

//####################################################################################################
// Sets the wall input.
//
// p_wall: A vector containing the wall input data.
//####################################################################################################
void System::set_walls(const std::vector<float>& p_wall) {
    CUDA_CHECK(cudaMemcpy(m_wall_in, p_wall.data(), m_width*m_height*sizeof(float), cudaMemcpyHostToDevice));
}

//####################################################################################################
// Updates the output arrays (density and velocity) from the device state arrays.
//####################################################################################################
void System::update_output() {
    dim3 grid(m_width, m_height);
    k_update_output<<<grid, 128>>>(m_width, m_size, m_state, m_d, m_u, m_v);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(m_d_out.data(), m_d, m_width*m_height*sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(m_u_out.data(), m_u, m_width*m_height*sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(m_v_out.data(), m_v, m_width*m_height*sizeof(float), cudaMemcpyDeviceToHost));
    m_flag_output_ready.set();
    m_flag_output_requested.unset();
}

//####################################################################################################
// Updates the wall array on the device from the host input array.
//####################################################################################################
void System::update_walls() {
    const int block_size = 32;
    dim3 block(block_size, block_size);
    dim3 grid((m_width + block_size - 1)/block_size, (m_height + block_size - 1)/block_size);
    k_copy_wall<<<grid, block>>>(m_width, m_height, m_wall_in, m_wall);
    CUDA_CHECK(cudaGetLastError());
    k_update_boundaries_wall<<<grid, block>>>(m_width, m_height, m_wall);
    CUDA_CHECK(cudaGetLastError());
    m_flag_input_available.unset();
}

//####################################################################################################
// Wraps the interaction kernel call based on the velocity space size.
//####################################################################################################
void System::interact() {
    dim3 grid(m_width, m_height);
    switch(m_size) {
        case 11: {
            k_interact<11><<<grid, dim3(11, 11)>>>(m_width, m_size, m_state, m_wall, m_rngs);
            break;
        }
        case 13: {
            k_interact<13><<<grid, dim3(13, 13)>>>(m_width, m_size, m_state, m_wall, m_rngs);
            break;
        }
        default:
            throw std::invalid_argument("System::interact: unsupported velocity space size.");
    }
    CUDA_CHECK(cudaGetLastError());
}

//####################################################################################################
// Advances the simulation by one step (interaction + transport).
//####################################################################################################
void System::step() {
    interact();
    dim3 grid(m_width, m_height);
    dim3 block(m_size, m_size);
    k_update_boundaries<<<grid, block>>>(m_width, m_height, m_size, m_state);
    CUDA_CHECK(cudaGetLastError());
    k_transport<<<grid, block>>>(m_width, m_size, m_state, m_state_);
    CUDA_CHECK(cudaGetLastError());
    std::swap(m_state, m_state_);
}

//####################################################################################################
// Runs the simulation loop until a stop is requested. Handles input, output, and pause requests.
//####################################################################################################
void System::run() {
    try {
        while(!m_flag_stop_requested.is_set()) {
            if(m_flag_output_requested.is_set()) {
                update_output();
            }
            if(m_flag_input_available.is_set()) {
                update_walls();
            }
            if(m_flag_pause_requested.is_set()) {
                std::this_thread::sleep_for(std::chrono::microseconds(1000));
                continue;
            }
            step();
            CUDA_CHECK(cudaStreamSynchronize(0));
        }
    }
    catch(...) {
        m_flag_stop_requested.set();
        m_flag_input_available.unset();
        throw;
    }
    m_flag_input_available.unset();
}

//####################################################################################################
// Frees the device memory allocated for the simulation.
//####################################################################################################
void System::free_device_memory() noexcept {
    const auto release = [](auto& p_pointer, const char* p_name) {
        if(p_pointer != nullptr) {
            const cudaError_t error = cudaFree(p_pointer);
            if(error != cudaSuccess) {
                std::fprintf(
                    stderr, "cudaFree(%s): %s\n",
                    p_name, cudaGetErrorString(error)
                );
            }
            p_pointer = nullptr;
        }
    };

    release(m_rngs, "m_rngs");
    release(m_v, "m_v");
    release(m_u, "m_u");
    release(m_d, "m_d");
    release(m_wall, "m_wall");
    release(m_wall_in, "m_wall_in");
    release(m_state_, "m_state_");
    release(m_state, "m_state");
}

//####################################################################################################
// Destructor for the System class. Frees device memory.
//####################################################################################################
System::~System() noexcept {
    free_device_memory();
}