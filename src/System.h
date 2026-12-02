#ifndef SYSTEM_H
#define SYSTEM_H

#include <vector>
#include <utility>
#include <memory>
#include <atomic>
#include <mutex>

//########################################################################################################
// Forward declaration for the cuRAND state structure used for random number generation on the GPU.
//########################################################################################################
struct curandStatePhilox4_32_10;
typedef struct curandStatePhilox4_32_10 curandStatePhilox4_32_10_t;

//########################################################################################################
// Deleter for device memory allocated with cudaMalloc.
//########################################################################################################
struct dev_deleter {
    void operator()(void* p_pointer) const noexcept;
};

template <typename T>
using dev_ptr = std::unique_ptr<T, dev_deleter>;

//########################################################################################################
// System class for managing the Lattice Boidmann simulation. See the readme for more details on the
// simulation model..
//########################################################################################################
class System {
public:
    System(const int p_width, const int p_height, const int p_size);

    System(const System&) = delete;
    System& operator=(const System&) = delete;

    void request_output();
    bool try_get_output();
    void pause();
    void resume();
    bool is_paused() const;
    void stop();
    
    const std::vector<float>& get_density() const;
    std::pair<const std::vector<float>&, const std::vector<float>&> get_uv() const;
    void set_walls(const std::vector<float>& p_wall);
    void run();

private:
    //########################################################################################################
    // Output state for managing the status of simulation output.
    //
    // States:
    // - Idle: No output requested.
    // - Requested: Output has been requested but not yet processed.
    // - Processing: Output is being generated.
    // - Ready: Output is ready to be consumed.
    //########################################################################################################
    enum class Output_state {
        Idle,
        Requested,
        Processing,
        Ready
    };

    const int m_width;
    const int m_height;
    const int m_size;
    dev_ptr<float> m_state;
    dev_ptr<float> m_state_;    // auxiliary state buffer
    dev_ptr<float> m_wall;
    dev_ptr<float> m_d;
    dev_ptr<float> m_u;
    dev_ptr<float> m_v;
    dev_ptr<curandStatePhilox4_32_10_t> m_rngs;
    std::vector<float> m_d_out;
    std::vector<float> m_u_out;
    std::vector<float> m_v_out;
    std::vector<float> m_wall_padded;   // wall data with a periodic halo
    std::atomic<Output_state> m_output_state{Output_state::Idle};
    std::atomic<bool> m_stopping{false};
    std::atomic<bool> m_paused{false};
    std::atomic<bool> m_wall_changed{false};
    std::mutex m_wall_mutex;            // guards m_wall_padded

    void update_output();
    void update_walls();
    void interact();
    void step();
};

#endif // SYSTEM_H