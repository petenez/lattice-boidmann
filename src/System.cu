#include <random>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <math_constants.h>
#include <cub/block/block_reduce.cuh>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <limits>
#include <thread>
#include <chrono>
#include <algorithm>

#include "System.h"

namespace {
    //////////////////////////////////////////////////////////////////////////////////////////////////////////
    // Checks the result of a CUDA operation and throws an exception if it failed.
    //
    // Parameters:
    // - p_error: The CUDA error code to check.
    // - p_expression: The string representation of the CUDA expression.
    // - p_file: The file in which the CUDA expression is located.
    // - p_line: The line number of the CUDA expression.
    //////////////////////////////////////////////////////////////////////////////////////////////////////////
    inline void cuda_check(cudaError_t p_error, const char* p_expression, const char* p_file, int p_line) {
        if(p_error != cudaSuccess) {
            throw std::runtime_error(
                std::string(p_file) + ":" + std::to_string(p_line)
                + ": " + p_expression + ": " + cudaGetErrorString(p_error)
            );
        }
    }

    //////////////////////////////////////////////////////////////////////////////////////////////////////////
    // Macro for checking the result of a CUDA operation.
    //////////////////////////////////////////////////////////////////////////////////////////////////////////
    #define CUDA_CHECK(expression) \
    cuda_check((expression), #expression, __FILE__, __LINE__)

    //////////////////////////////////////////////////////////////////////////////////////////////////////////
    // Allocates zero-initialized device memory for p_num elements of type T.
    //
    // Parameters:
    // - p_num: The number of elements to allocate.
    // Returns:
    // - A dev_ptr<T> pointing to the allocated device memory.
    //////////////////////////////////////////////////////////////////////////////////////////////////////////
    template <typename T>
    dev_ptr<T> device_alloc(const size_t p_num) {
        void* pointer = nullptr;
        CUDA_CHECK(cudaMalloc(&pointer, p_num*sizeof(T)));
        dev_ptr<T> result(static_cast<T*>(pointer));
        CUDA_CHECK(cudaMemset(pointer, 0, p_num*sizeof(T)));
        return result;
    }

    //////////////////////////////////////////////////////////////////////////////////////////////////////////
    // Initializes the state array with random values.
    //
    // Parameters:
    // - p_width: The width of the cell grid.
    // - p_size: The linear size of the velocity distribution.
    // - p_state: The state array to initialize.
    // - p_seed: The random seed.
    //////////////////////////////////////////////////////////////////////////////////////////////////////////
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

    //////////////////////////////////////////////////////////////////////////////////////////////////////////
    // Initializes the random number generators for each cell.
    //
    // Parameters:
    // - p_width: The width of the cell grid.
    // - p_height: The height of the cell grid.
    // - p_rngs: The array of random number generators to initialize.
    // - p_seed: The random seed.
    //////////////////////////////////////////////////////////////////////////////////////////////////////////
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

    //////////////////////////////////////////////////////////////////////////////////////////////////////////
    // Block-wise reduction for computing means of the state array within a block.
    //////////////////////////////////////////////////////////////////////////////////////////////////////////
    template <int t_size>
    using reduce = cub::BlockReduce<float, t_size, cub::BLOCK_REDUCE_WARP_REDUCTIONS, t_size>;

    //////////////////////////////////////////////////////////////////////////////////////////////////////////
    // Reduces the state array within a block to compute local mass and mean velocity.
    //
    // Parameters:
    // - p_width: Width of the cell grid.
    // - p_size: Size of the velocity distribution.
    // - p_state: The state array.
    // - p_m: The output per-cell mass.
    // - p_u_mean: The output per-cell mean velocity x-component.
    // - p_v_mean: The output per-cell mean velocity y-component.
    //////////////////////////////////////////////////////////////////////////////////////////////////////////
    template <int t_size>
    __device__ __forceinline__
    void k_reduce_means(const int p_width, const int p_size, float* p_state, float& p_m, float& p_u_mean, float& p_v_mean) {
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
        float Sd = inside ? d : 0.0f;
        float Su = inside ? d*u : 0.0f;
        float Sv = inside ? d*v : 0.0f;
        Sd = reduce<t_size>().Sum(Sd);
        __syncthreads();
        Su = reduce<t_size>().Sum(Su);
        __syncthreads();
        Sv = reduce<t_size>().Sum(Sv);
        if(threadIdx.x == 0 && threadIdx.y == 0) {
            p_m = Sd;
            p_u_mean = Sd != 0.0f ? Su/Sd : 0.0f;
            p_v_mean = Sd != 0.0f ? Sv/Sd : 0.0f;
        }
        __syncthreads();
    }

    //////////////////////////////////////////////////////////////////////////////////////////////////////////
    // Interpolates the velocity distribution using bilinear interpolation.
    //
    // Parameters:
    // - p_width: Width of the cell grid.
    // - p_size: Size of the velocity distribution.
    // - p_state: The state array.
    // - p_i_: The x-coordinate of the cell (padded).
    // - p_j_: The y-coordinate of the cell (padded).
    // - p_u: The velocity x-coordinate.
    // - p_v: The velocity y-coordinate.
    // Returns:
    // - The interpolated density at the given velocity.
    //////////////////////////////////////////////////////////////////////////////////////////////////////////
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

    //////////////////////////////////////////////////////////////////////////////////////////////////////////
    // Performs the interaction step for the simulation. Here, the boids
    // - 1. try to match their velocities with their peers within the cell (the velocity distribution is
    //   shrunk down in velocity space about the mean velocity),
    // - 2. pursue the goal velocity (the velocity distribution is translated radially and proportionally
    //   to the difference of the mean velocity from the goal velocity),
    // - 3. incorporate random perturbations (the velocity distribution is translated by a small random
    //   step in velocity),
    // - 4. steer away from the soft walls (the velocity distribution is translated in reverse gradient
    //   direction).
    // The resulting distributions are capped and renormalized to retain the total mass. If all mass in a
    // cell is lost, it is reassigned to zero velocity. If requested, the output density and velocity arrays
    // are updated before changes are applied to the state array.
    //
    // Parameters:
    // - p_width: Width of the cell grid.
    // - p_size: Size of the velocity distribution.
    // - p_state: The state array.
    // - p_wall: The padded wall array.
    // - p_rngs: The array of random number generator states.
    // - p_d_out: The output array for density. Nullptr if not requested.
    // - p_u_out: The output array for mean velocity x-component. Nullptr if not requested.
    // - p_v_out: The output array for mean velocity y-component. Nullptr if not requested.
    //////////////////////////////////////////////////////////////////////////////////////////////////////////
    template <int t_size>
    __global__ void k_interact(
        const int p_width,
        const int p_size,
        float* p_state,
        float* p_wall,
        curandStatePhilox4_32_10_t* p_rngs,
        float* p_d_out,
        float* p_u_out,
        float* p_v_out
    ) {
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
        __shared__ float m;
        __shared__ float u_mean;
        __shared__ float v_mean;
        k_reduce_means<t_size>(p_width, p_size, p_state, m, u_mean, v_mean);
        // update density and mean velocity output if requested
        if(p_d_out != nullptr && k == 0 && l == 0) {
            const int ij = p_width*j + i;
            p_d_out[ij] = m;
            p_u_out[ij] = u_mean;
            p_v_out[ij] = v_mean;
        }
        if(m == 0.0f) {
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
        //   - translate in reverse wall gradient direction
        
        // known destination velocity = [shrink] + [translate] + [random] + [wall], solve for unknown source velocity:
        // u_dst = [c_shrink*(u_src - u_mean) + u_mean] + [c_trans*(vel_goal/|u_mean| - 1)*u_mean] + [u_rand] + [u_wall]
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
        const float prev_m = m;
        __syncthreads();
        k_reduce_means<t_size>(p_width, p_size, p_state, m, u_mean, v_mean);
        if(m > 0.0f) {
            p_state[ijkl] = p_state[ijkl]/m*prev_m;
        }
        else {
            // all mass was lost --> set prev_m to zero velocity component
            if(k == 0 && l == 0) {
                p_state[ijkl + (p_size + 1)*size_2] = prev_m;
            }
        }
    }

    //////////////////////////////////////////////////////////////////////////////////////////////////////////
    // Updates the periodic halo cells of the padded state array.
    //
    // Parameters:
    // - p_width  - Width of the cell grid.
    // - p_height - Height of the cell grid.
    // - p_size   - Size of the velocity space.
    // - p_state  - Pointer to the state array.
    //////////////////////////////////////////////////////////////////////////////////////////////////////////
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

    //////////////////////////////////////////////////////////////////////////////////////////////////////////
    // Performs the transport step for the simulation. Density is transported to neighboring cells based
    // on the corresponding discrete velocities.
    //
    // Parameters:
    // - p_width  - Width of the cell grid.
    // - p_size   - Size of the velocity space.
    // - p_state  - The current state array.
    // - p_state_ - The updated state array.
    //////////////////////////////////////////////////////////////////////////////////////////////////////////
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

//////////////////////////////////////////////////////////////////////////////////////////////////////////
// Constructor for the System class. Initializes the simulation state and allocates device memory.
//
// Parameters:
// - p_width  - Width of the simulation grid.
// - p_height - Height of the simulation grid.
// - p_size   - Size of the velocity space. Must be odd.
//////////////////////////////////////////////////////////////////////////////////////////////////////////
System::System(const int p_width, const int p_height, const int p_size)
    :
    m_width(p_width),
    m_height(p_height),
    m_size(p_size)
{
    if(p_size%2 == 0) {
        throw std::invalid_argument("System::System: p_size must be odd.");
    }
    if(!(p_size == 11 || p_size == 13)) {
        throw std::invalid_argument("System::System: Only p_size 11 or 13 supported.");
    }
    if(p_width < 1 || p_height < 1 || p_size < 1) {
        throw std::invalid_argument("System::System: Dimensions must be positive.");
    }
    if(p_height > 65535) {
        throw std::invalid_argument("System::System: p_height too large for CUDA grid dimension.");
    }
    const long long state_size_64 = static_cast<long long>(p_width + p_size/2*2)*(p_height + p_size/2*2)*p_size*p_size;
    if(state_size_64 > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("System::System: Dimensions too large for 32-bit state indexing.");
    }

    const int size_sq = m_size*m_size;
    // padded dimensions
    const int width_pad = m_width + m_size/2*2;
    const int height_pad = m_height + m_size/2*2;

    const int num_cells = m_width*m_height;
    const int state_size = width_pad*height_pad*size_sq;
    m_state = device_alloc<float>(state_size);
    m_state_ = device_alloc<float>(state_size);
    m_wall = device_alloc<float>((m_width + 2)*(m_height + 2));
    m_d = device_alloc<float>(num_cells);
    m_u = device_alloc<float>(num_cells);
    m_v = device_alloc<float>(num_cells);
    m_rngs = device_alloc<curandStatePhilox4_32_10_t>(num_cells);
    m_d_out.resize(num_cells);
    m_u_out.resize(num_cells);
    m_v_out.resize(num_cells);
    m_d_out_.resize(num_cells);
    m_u_out_.resize(num_cells);
    m_v_out_.resize(num_cells);
    m_wall_padded.assign((m_width + 2)*(m_height + 2), 0.0f);

    dim3 grid(m_width, m_height);
    dim3 block(m_size, m_size);
    std::random_device rd;
    unsigned long long seed = rd();

    k_initialize_state<<<grid, block>>>(m_width, m_size, m_state.get(), seed);
    CUDA_CHECK(cudaGetLastError());

    const int threads = 256;
    dim3 grid_rng((m_width*m_height + threads - 1)/threads);
    k_initialize_rngs<<<grid_rng, threads>>>(m_width, m_height, m_rngs.get(), seed);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaStreamSynchronize(0));
}

//////////////////////////////////////////////////////////////////////////////////////////////////////
// Requests to pause the simulation.
//////////////////////////////////////////////////////////////////////////////////////////////////////
void System::pause() {
    m_paused = true;
}

//////////////////////////////////////////////////////////////////////////////////////////////////////
// Requests to resume the simulation.
//////////////////////////////////////////////////////////////////////////////////////////////////////
void System::resume() {
    m_paused = false;
}

//////////////////////////////////////////////////////////////////////////////////////////////////////
// Checks if the simulation is paused.
//
// Returns true if the simulation is paused, false otherwise.
//////////////////////////////////////////////////////////////////////////////////////////////////////
bool System::is_paused() const {
    return m_paused;
}

//////////////////////////////////////////////////////////////////////////////////////////////////////
// Requests the simulation to stop.
//////////////////////////////////////////////////////////////////////////////////////////////////////
void System::stop() {
    m_stopping = true;
    wake();
}

//////////////////////////////////////////////////////////////////////////////////////////////////////
// Wakes the simulation thread if it is waiting for something to happen. Taking the mutex before
// notifying guarantees that a waiter that just evaluated its condition cannot miss the notification.
//////////////////////////////////////////////////////////////////////////////////////////////////////
void System::wake() {
    { std::lock_guard<std::mutex> lock(m_wake_mutex); }
    m_wake_cv.notify_all();
}

//////////////////////////////////////////////////////////////////////////////////////////////////////
// Requests simulation output. Sets the output state to Requested if it was Idle. Otherwise, does
// nothing. The output is produced once the configured number of steps since the previous output has
// been simulated.
//////////////////////////////////////////////////////////////////////////////////////////////////////
void System::request_output() {
    Output_state expected = Output_state::Idle;
    if(m_output_state.compare_exchange_strong(expected, Output_state::Requested)) {
        wake();
    }
}

//////////////////////////////////////////////////////////////////////////////////////////////////////
// Tries to get the simulation output. On success, the arrays returned by get_density() and get_uv()
// are replaced by the new output and stay unchanged until the next successful call.
//
// Returns true if the output was ready and sets the output state to Idle. Otherwise, returns false.
//////////////////////////////////////////////////////////////////////////////////////////////////////
bool System::try_get_output() {
    if(m_output_state != Output_state::Ready) {
        return false;
    }
    // only this thread leaves the Ready state and the simulation does not write while it is set
    m_d_out.swap(m_d_out_);
    m_u_out.swap(m_u_out_);
    m_v_out.swap(m_v_out_);
    m_output_state = Output_state::Idle;
    return true;
}

//////////////////////////////////////////////////////////////////////////////////////////////////////
// Gets the density output.
//
// Returns the density output.
//////////////////////////////////////////////////////////////////////////////////////////////////////
const std::vector<float>& System::get_density() const {
    return m_d_out;
}

//////////////////////////////////////////////////////////////////////////////////////////////////////
// Gets the velocity output (u and v components).
//
// Returns a pair of vectors containing the u and v velocity components.
//////////////////////////////////////////////////////////////////////////////////////////////////////
std::pair<const std::vector<float>&, const std::vector<float>&> System::get_uv() const {
    return {m_u_out, m_v_out};
}

//////////////////////////////////////////////////////////////////////////////////////////////////////
// Sets the wall input. The data is padded with a periodic halo on the host and staged for upload,
// which the simulation thread performs before its next step. Never waits for the simulation.
//
// Parameters:
// - p_wall: A vector containing the wall input data (width*height values).
//////////////////////////////////////////////////////////////////////////////////////////////////////
void System::set_walls(const std::vector<float>& p_wall) {
    if(p_wall.size() != static_cast<size_t>(m_width)*m_height) {
        throw std::invalid_argument("System::set_walls: Wall data size does not match the grid size.");
    }
    const size_t stride = static_cast<size_t>(m_width) + 2;
    std::lock_guard<std::mutex> lock(m_wall_mutex);
    // benefit of parallelization negligible
    for(int j = 0; j < m_height; ++j) {
        const float* row_in = &p_wall[static_cast<size_t>(m_width)*j];
        float* row_out = &m_wall_padded[stride*(j + 1)];
        std::copy_n(row_in, m_width, row_out + 1);
        row_out[0] = row_in[m_width - 1];           // left halo: wrapped from the rightmost cell
        row_out[m_width + 1] = row_in[0];           // right halo: wrapped from the leftmost cell
    }
    // top halo row: wrapped from the last row; bottom halo row: wrapped from the first row
    // halo corners are not used for anything
    std::copy_n(&m_wall_padded[stride*m_height + 1], m_width, &m_wall_padded[1]);
    std::copy_n(&m_wall_padded[stride + 1], m_width, &m_wall_padded[stride*(m_height + 1) + 1]);
    m_wall_changed = true;
    wake();
}

//////////////////////////////////////////////////////////////////////////////////////////////////////
// Copies the density and velocity output from the device to the host, and marks the output ready.
//////////////////////////////////////////////////////////////////////////////////////////////////////
void System::update_output() {
    CUDA_CHECK(cudaMemcpy(m_d_out_.data(), m_d.get(), m_width*m_height*sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(m_u_out_.data(), m_u.get(), m_width*m_height*sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(m_v_out_.data(), m_v.get(), m_width*m_height*sizeof(float), cudaMemcpyDeviceToHost));
    m_output_state = Output_state::Ready;
}

//////////////////////////////////////////////////////////////////////////////////////////////////////
// Uploads the staged padded wall array to the device.
//////////////////////////////////////////////////////////////////////////////////////////////////////
void System::update_walls() {
    std::lock_guard<std::mutex> lock(m_wall_mutex);
    CUDA_CHECK(cudaMemcpy(m_wall.get(), m_wall_padded.data(), m_wall_padded.size()*sizeof(float), cudaMemcpyHostToDevice));
    m_wall_changed = false;
}

//////////////////////////////////////////////////////////////////////////////////////////////////////
// Wraps the interaction kernel call based on the velocity space size. If output is requested and due,
// passes the related pointers and sets the state to Processing.
//////////////////////////////////////////////////////////////////////////////////////////////////////
void System::interact() {
    if(m_steps_until_output <= 0) {
        Output_state expected = Output_state::Requested;
        if(m_output_state.compare_exchange_strong(expected, Output_state::Processing)) {
            m_steps_until_output = m_steps_per_frame;
        }
    }
    const bool output = (m_output_state == Output_state::Processing);
    float* d = output ? m_d.get() : nullptr;
    float* u = output ? m_u.get() : nullptr;
    float* v = output ? m_v.get() : nullptr;
    dim3 grid(m_width, m_height);
    switch(m_size) {
        case 11: {
            k_interact<11><<<grid, dim3(11, 11)>>>(m_width, m_size, m_state.get(), m_wall.get(), m_rngs.get(), d, u, v);
            break;
        }
        case 13: {
            k_interact<13><<<grid, dim3(13, 13)>>>(m_width, m_size, m_state.get(), m_wall.get(), m_rngs.get(), d, u, v);
            break;
        }
        default:
            throw std::invalid_argument("System::interact: Unsupported velocity space size.");
    }
    CUDA_CHECK(cudaGetLastError());
}

//////////////////////////////////////////////////////////////////////////////////////////////////////
// Advances the simulation by one step (interaction + boundary update + transport). Also decrements
// the steps-until-output counter.
//////////////////////////////////////////////////////////////////////////////////////////////////////
void System::step() {
    interact();
    dim3 grid(m_width, m_height);
    dim3 block(m_size, m_size);
    k_update_boundaries<<<grid, block>>>(m_width, m_height, m_size, m_state.get());
    CUDA_CHECK(cudaGetLastError());
    k_transport<<<grid, block>>>(m_width, m_size, m_state.get(), m_state_.get());
    CUDA_CHECK(cudaGetLastError());
    std::swap(m_state, m_state_);
    --m_steps_until_output;
}

//////////////////////////////////////////////////////////////////////////////////////////////////////
// Runs the simulation loop until a stop is requested. Handles input, output, and pause requests.
// Output is produced every m_steps_per_frame steps. When output is due but has not been requested,
// the simulation waits for the request instead of stepping further.
//////////////////////////////////////////////////////////////////////////////////////////////////////
void System::run() {
    try {
        while(!m_stopping) {
            if(m_wall_changed) {
                update_walls();
            }
            if(m_paused) {
                std::this_thread::sleep_for(std::chrono::microseconds(1000));
                continue;
            }
            if(m_steps_until_output <= 0 && m_output_state != Output_state::Requested) {
                std::unique_lock<std::mutex> lock(m_wake_mutex);
                m_wake_cv.wait_for(lock, std::chrono::milliseconds(1), [this] {
                    return m_stopping || m_wall_changed || m_output_state == Output_state::Requested;
                });
                continue;
            }
            step();
            CUDA_CHECK(cudaStreamSynchronize(0));
            if(m_output_state == Output_state::Processing) {
                update_output();
            }
        }
    }
    catch(...) {
        m_stopping = true;
        throw;
    }
}

//////////////////////////////////////////////////////////////////////////////////////////////////////
// Deleter for device memory allocated with cudaMalloc.
//
// Parameters:
// - p_pointer: Pointer to the device memory to be freed.
//////////////////////////////////////////////////////////////////////////////////////////////////////
void dev_deleter::operator()(void* p_pointer) const noexcept {
    const cudaError_t error = cudaFree(p_pointer);
    if(error != cudaSuccess) {
        std::fprintf(stderr, "cudaFree: %s\n", cudaGetErrorString(error));
    }
}