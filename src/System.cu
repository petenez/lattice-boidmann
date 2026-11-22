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
    inline void cuda_check(
        cudaError_t p_error,
        const char* p_expression,
        const char* p_file,
        int p_line
    ) {
        if(p_error != cudaSuccess) {
            throw std::runtime_error(
                std::string(p_file) + ":" + std::to_string(p_line)
                + ": " + p_expression + ": " + cudaGetErrorString(p_error)
            );
        }
    }

    #define CUDA_CHECK(expression) \
    cuda_check((expression), #expression, __FILE__, __LINE__)

    __global__ void k_initialize_state(const int p_width, const int p_size, float* p_state, unsigned long long p_seed) {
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
        /*if((i - p_width/2)*(i - p_width/2) + (j - p_width/2)*(j - p_width/2) > 25) {
            return;
        }*/
        const int i_ = i + size_2;
        const int j_ = j + size_2;
        const int size_sq = p_size*p_size;
        const int width_pad = p_width + 2*size_2;
        const int ijkl = size_sq*(width_pad*j_ + i_) + p_size*l + k;
        curandStatePhilox4_32_10_t rng;
        curand_init(p_seed, ijkl, 0, &rng);
        p_state[ijkl] = curand_uniform(&rng);
    }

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

    template <int t_size>
    using reduce = cub::BlockReduce<float, t_size, cub::BLOCK_REDUCE_WARP_REDUCTIONS, t_size>;

    template <int t_size>
    __device__ __forceinline__
    void k_reduce_means(
            const int p_width,
            const int p_size,
            float* p_state,
            float& p_m_mean,
            float& p_u_mean,
            float& p_v_mean
    ) {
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
        float m = inside ? d : 0.0f;
        float mu = inside ? d*u : 0.0f;
        float mv = inside ? d*v : 0.0f;
        m = reduce<t_size>().Sum(m);
        __syncthreads();
        mu = reduce<t_size>().Sum(mu);
        __syncthreads();
        mv = reduce<t_size>().Sum(mv);
        if(threadIdx.x == 0 && threadIdx.y == 0) {
            p_m_mean = m;
            p_u_mean = m != 0.0f ? mu/m : 0.0f;
            p_v_mean = m != 0.0f ? mv/m : 0.0f;
        }
        __syncthreads();
    }

    __device__ __forceinline__
    float k_interpolate(
        const int p_width,
        const int p_size,
        const float* p_state,
        const int p_i_,
        const int p_j_,
        const float p_x,
        const float p_y
    ) {
        const int size_2 = p_size/2;
        const int size_sq = p_size*p_size;
        const int width_pad = p_width + 2*size_2;
        const float k = p_x + size_2;
        const float l = p_y + size_2;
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

    template <int t_size>
    __global__ void k_interact(const int p_width, const int p_size, float* p_state, float* p_p, curandStatePhilox4_32_10_t* p_rngs) {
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

        // transform
        // - shrink with mean velocity as center
        //   - if zero potential:
        //     - translate radially toward goal velocity (step proportional to distance from goal velocity*) + random step
        //   - if nonzero potential: // implement later
        //     - translate toward goal velocity in negative gradient direction (* and to min(buffer, potential)) + random step
        
        // u_dst = c_shrink*(u_src - u_mean) + u_mean + c_trans*(R/|u_mean| - 1)*u_mean + u_rand
        // u_src = u_mean + (u_dst - u_mean - c_trans*(R/|u_mean| - 1)*u_mean - u_rand)/c_shrink
        // u_src = (u_dst + (c_shrink - 1 - c_trans*(R/|u_mean| - 1))*u_mean - u_rand)/c_shrink
        // u_src = (u_dst + temp*u_mean - u_rand)/c_shrink

        // TODO: prevent mass loss
        // u_mean_new = u_mean + c_trans*(R/|u_mean| - 1)*u_mean + u_rand
        // u_mean_new = |u_mean_new| < R ? u_mean_new : R*u_mean_new/|u_mean_new|

        float d = 0.0f;
        if(u*u + v*v < size_2*size_2) {
            const int ij_ = (p_width + 2)*(j + 1) + (i + 1);
            const float c_shrink = 0.75f;
            const float c_trans = 0.25f;
            const float vel_goal = CUDART_PI_F;
            const float vel_mean_abs = sqrtf(u_mean*u_mean + v_mean*v_mean);
            const float c_temp = vel_mean_abs == 0.0f ? 0.0f : c_shrink - 1.0f - c_trans*(vel_goal/vel_mean_abs - 1.0f);
            const float _c_shrink = 1.0f/c_shrink;
            const float px = 0.5f*(p_p[ij_ + 1] - p_p[ij_ - 1]);
            const float py = 0.5f*(p_p[ij_ + (p_width + 2)] - p_p[ij_ - (p_width + 2)]);
            const float u_src = (u + c_temp*u_mean - u_rand)*_c_shrink + px;
            const float v_src = (v + c_temp*v_mean - v_rand)*_c_shrink + py;
            d = k_interpolate(p_width, p_size, p_state, i_, j_, u_src, v_src);
                

                // u_dst = c_shrink*(u_src - u_mean) + u_mean + [ min(5, p)/5*(-vel_goal*g/|g| - u_mean) ] + u_rand
                // u_src = u_mean + (u_dst - u_mean - [ min(5, p)/5*(-vel_goal*g/|g| - u_mean) ] - u_rand)/c_shrink
                
                // TODO: m_p needs to be periodic too
                /*const float gx = p[ij + 1] - p[ij - 1];
                const float gy = p[ij + p_width] - p[ij - p_width];
                const float g_abs = sqrtf(gx*gx + gy*gy);*/
        }
        __syncthreads();
        p_state[ijkl] = d;

        // normalize density to conserve mass
        const float m_prev = m_mean;
        __syncthreads();
        k_reduce_means<t_size>(p_width, p_size, p_state, m_mean, u_mean, v_mean);
        if(m_mean > 0.0f) {
            p_state[ijkl] = (p_state[ijkl]/m_mean)*m_prev;
        }
        else {
            // all mass was lost --> distribute m_prev evenly inside the circle
            if(k == 0 && l == 0) {
                //printf("Warning: k_interact: All mass was lost at (i=%d, j=%d), redistributing m_prev = %f\n", i, j, m_prev);
                p_state[ijkl + (p_size + 1)*size_2] = m_prev;
            }
            /*int num_inside = 0;
            for(int k = 0; k < p_size; ++k) {
                for(int l = 0; l < p_size; ++l) {
                    const int u = k - size_2;
                    const int v = l - size_2;
                    if(u*u + v*v < size_2*size_2) {
                        ++num_inside;
                    }
                }
            }
            const float d = m_prev/num_inside;
            if(u*u + v*v < size_2*size_2) {
                p_state[ijkl] = d;
            }*/
        }
    }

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

    // for debugging
    __global__ void k_count_mass(const int p_width, const int p_size, const float* p_state, float* p_mass) {
        const int i = blockIdx.x;
        const int j = blockIdx.y;
        const int size_2 = p_size/2;
        const int i_ = i + size_2;
        const int j_ = j + size_2;
        const int size_sq = p_size*p_size;
        float sd = 0.0f;
        for(int kl = threadIdx.x; kl < size_sq; kl += blockDim.x) {
            const int k = kl%p_size;
            const int l = kl/p_size;
            const int u = k - size_2;
            const int v = l - size_2;
            if(u*u + v*v < size_2*size_2) {
                const int width_pad = p_width + 2*size_2;
                const int ijkl = size_sq*(width_pad*j_ + i_) + p_size*l + k;
                sd += p_state[ijkl];
            }
        }
        using Reduce = cub::BlockReduce<float, 128>;
        __shared__ Reduce::TempStorage temp;
        const float d_sum = Reduce(temp).Sum(sd);
        if(threadIdx.x == 0) {
            atomicAdd(p_mass, d_sum);
        }
    }

    __global__ void k_copy_potential(const int p_width, const int p_height, const float* p_p_in, float* p_p) {
        const int i = blockDim.x*blockIdx.x + threadIdx.x;
        const int j = blockDim.y*blockIdx.y + threadIdx.y;
        if(i >= p_width || j >= p_height) return;
        const int ij = p_width*j + i;
        const int ij_ = (p_width + 2)*(j + 1) + (i + 1);
        p_p[ij_] = p_p_in[ij];
    }

    __global__ void k_update_boundaries_potential(const int p_width, const int p_height, float* p_p) {
        const int i = blockDim.x*blockIdx.x + threadIdx.x;
        const int j = blockDim.y*blockIdx.y + threadIdx.y;
        if(i >= p_width || j >= p_height) return;
        const int ij_ = (p_width + 2)*(j + 1) + (i + 1);
        if(i == 0) {
            p_p[ij_ + p_width] = p_p[ij_];
        }
        else if(i == p_width - 1) {
            p_p[ij_ - p_width] = p_p[ij_];
        }
        if(j == 0) {
            p_p[ij_ + (p_width + 2)*p_height] = p_p[ij_];
        }
        else if(j == p_height - 1) {
            p_p[ij_ - (p_width + 2)*p_height] = p_p[ij_];
        }
    }

    __global__ void k_update_output(const int p_width, const int p_size, float* p_state, float* p_d, float* p_u, float* p_v) {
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
}   // namespace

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

    // padded dimensions
    const int size_sq = m_size*m_size;
    const int width_pad = m_width + m_size/2*2;
    const int height_pad = m_height + m_size/2*2;

    try {
        CUDA_CHECK(cudaMalloc(&m_state, width_pad*height_pad*size_sq*sizeof(float)));
        CUDA_CHECK(cudaMalloc(&m_state_, width_pad*height_pad*size_sq*sizeof(float)));
        CUDA_CHECK(cudaMalloc(&m_p, (m_width + 2)*(m_height + 2)*sizeof(float)));
        CUDA_CHECK(cudaMalloc(&m_p_in, m_width*m_height*sizeof(float)));
        CUDA_CHECK(cudaMalloc(&m_d, m_width*m_height*sizeof(float)));
        CUDA_CHECK(cudaMalloc(&m_u, m_width*m_height*sizeof(float)));
        CUDA_CHECK(cudaMalloc(&m_v, m_width*m_height*sizeof(float)));
        CUDA_CHECK(cudaMalloc(&m_rngs, m_width*m_height*sizeof(curandStatePhilox4_32_10_t)));
        CUDA_CHECK(cudaMemset(m_state, 0.0f, width_pad*height_pad*size_sq*sizeof(float)));
        CUDA_CHECK(cudaMemset(m_state_, 0.0f, width_pad*height_pad*size_sq*sizeof(float)));
        CUDA_CHECK(cudaMemset(m_p, 0.0f, (m_width + 2)*(m_height + 2)*sizeof(float)));
        CUDA_CHECK(cudaMemset(m_p_in, 0.0f, m_width*m_height*sizeof(float)));
        CUDA_CHECK(cudaMemset(m_d, 0.0f, m_width*m_height*sizeof(float)));
        CUDA_CHECK(cudaMemset(m_u, 0.0f, m_width*m_height*sizeof(float)));
        CUDA_CHECK(cudaMemset(m_v, 0.0f, m_width*m_height*sizeof(float)));
        dim3 grid(m_width, m_height);
        dim3 block(m_size, m_size);
        std::random_device rd;
        unsigned long long seed = rd();

        // TODO: obstacles (remember to not initialize cells within m_size/2 of them)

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

Flag& System::get_flag_output_requested() {
    return m_flag_output_requested;
}

Flag& System::get_flag_output_ready() {
    return m_flag_output_ready;
}

Flag& System::get_flag_input_available() {
    return m_flag_input_available;
}

Flag& System::get_flag_pause_requested() {
    return m_flag_pause_requested;
}

Flag& System::get_flag_stop_requested() {
    return m_flag_stop_requested;
}

const std::vector<float>& System::get_density() const {
    return m_d_out;
}

std::pair<const std::vector<float>&, const std::vector<float>&> System::get_velocity() const {
    return {m_u_out, m_v_out};
}

void System::set_input(const std::vector<float>& p_p) {
    CUDA_CHECK(cudaMemcpy(m_p_in, p_p.data(), m_width*m_height*sizeof(float), cudaMemcpyHostToDevice));
}

void System::interact() {
    dim3 grid(m_width, m_height);
    switch(m_size) {
        case 11: {
            k_interact<11><<<grid, dim3(11, 11)>>>(m_width, m_size, m_state, m_p, m_rngs);
            break;
        }
        case 13: {
            k_interact<13><<<grid, dim3(13, 13)>>>(m_width, m_size, m_state, m_p, m_rngs);
            break;
        }
        default:
            throw std::invalid_argument("System::interact: unsupported velocity space size.");
    }
    CUDA_CHECK(cudaGetLastError());
}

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

void System::step() {
    // for debugging
    /*{
        float h_mass;
        float* d_mass;
        cudaMalloc(&d_mass, sizeof(float));
        cudaMemset(d_mass, 0, sizeof(float));
        dim3 grid(m_width, m_height);
        count_mass<<<grid, 128>>>(m_width, m_size, m_state, d_mass);
        cudaMemcpy(&h_mass, d_mass, sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(d_mass);
        printf("A: %f\n", h_mass);
    }*/

    // TODO: if still occurs, fix mass and velocity loss!

    // interact
    interact();
    
    dim3 grid(m_width, m_height);
    dim3 block(m_size, m_size);

    // update boundaries
    k_update_boundaries<<<grid, block>>>(m_width, m_height, m_size, m_state);
    CUDA_CHECK(cudaGetLastError());

    // transport
    k_transport<<<grid, block>>>(m_width, m_size, m_state, m_state_);
    CUDA_CHECK(cudaGetLastError());
    std::swap(m_state, m_state_);
}

void System::run() {
    try {
        while(!m_flag_stop_requested.is_set()) {
            if(m_flag_output_requested.is_set()) {
                update_output();
            }
            if(m_flag_input_available.is_set()) {
                const int block_size = 32;
                dim3 block(block_size, block_size);
                dim3 grid((m_width + block_size - 1)/block_size, (m_height + block_size - 1)/block_size);
                k_copy_potential<<<grid, block>>>(m_width, m_height, m_p_in, m_p);
                CUDA_CHECK(cudaGetLastError());
                k_update_boundaries_potential<<<grid, block>>>(m_width, m_height, m_p);
                CUDA_CHECK(cudaGetLastError());
                m_flag_input_available.unset();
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
        std::abort();
    }
    m_flag_input_available.unset();
}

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
    release(m_p, "m_p");
    release(m_state_, "m_state_");
    release(m_state, "m_state");
}

System::~System() noexcept {
    free_device_memory();
}