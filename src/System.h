#ifndef SYSTEM_H
#define SYSTEM_H

#include <vector>
#include <utility>
#include <memory>
#include <atomic>
#include <mutex>
#include <condition_variable>

//////////////////////////////////////////////////////////////////////////////////////////////////////////
// Forward declaration for the cuRAND state structure used for random number generation on the GPU.
//////////////////////////////////////////////////////////////////////////////////////////////////////////
struct curandStatePhilox4_32_10;
typedef struct curandStatePhilox4_32_10 curandStatePhilox4_32_10_t;

//////////////////////////////////////////////////////////////////////////////////////////////////////////
// Deleter for device memory allocated with cudaMalloc.
//////////////////////////////////////////////////////////////////////////////////////////////////////////
struct dev_deleter {
    void operator()(void* p_pointer) const noexcept;
};

template <typename T>
using dev_ptr = std::unique_ptr<T, dev_deleter>;

//////////////////////////////////////////////////////////////////////////////////////////////////////////
// System class for managing the Lattice Boidmann simulation. See the readme for more details on the
// simulation model.
//////////////////////////////////////////////////////////////////////////////////////////////////////////
class System {
public:
    System(const int p_width, const int p_height, const int p_size);
    System(const System&) = delete;
    System& operator=(const System&) = delete;

    void request_output();                              // request output (no-op if one is already pending)
    bool try_get_output();                              // retrieve the output if ready, replacing get_density()/get_uv() data
    void pause();                                       // request to pause the simulation
    void resume();                                      // resume the simulation if paused
    bool is_paused() const;                             // check if the simulation is currently paused
    void stop();                                        // request to stop the simulation, which makes run() return
    const std::vector<float>& get_density() const;      // get the density of the most recently retrieved output
    std::pair<const std::vector<float>&, const std::vector<float>&> get_uv() const; // get the velocity (u, v) of the most recently retrieved output
    void set_walls(const std::vector<float>& p_wall);   // stage the wall configuration for upload (never waits for the simulation)
    void run();                                         // run the simulation loop until stopped

private:
    //////////////////////////////////////////////////////////////////////////////////////////////////////////
    // Output state for managing the status of simulation output.
    //
    // States:
    // - Idle: No output requested.
    // - Requested: Output has been requested but not yet processed (it is processed once it is due).
    // - Processing: Output is being generated.
    // - Ready: Output is ready to be consumed.
    //////////////////////////////////////////////////////////////////////////////////////////////////////////
    enum class Output_state {
        Idle,
        Requested,
        Processing,
        Ready
    };

    const int m_width;                              // width of the simulation grid
    const int m_height;                             // height of the simulation grid
    const int m_size;                               // side length of the velocity distributions
    static constexpr int m_steps_per_frame = 1;     // number of simulation steps between consecutive outputs
    static_assert(m_steps_per_frame >= 1, "System: m_steps_per_frame must be at least 1.");
    int m_steps_until_output = 0;                   // only used by the simulation thread; output is due when <= 0
    dev_ptr<float> m_state;                         // main state array
    dev_ptr<float> m_state_;                        // auxiliary state array
    dev_ptr<float> m_wall;                          // padded wall array (device)
    dev_ptr<float> m_d;                             // output densities (device), written by k_interact when output is processed
    dev_ptr<float> m_u;                             // output mean velocity x-components (device)
    dev_ptr<float> m_v;                             // output mean velocity y-components (device)
    dev_ptr<curandStatePhilox4_32_10_t> m_rngs;     // random number generator states for each grid cell
    std::vector<float> m_d_out;                     // output densities seen by the caller, stable until the next successful try_get_output
    std::vector<float> m_u_out;                     // output mean velocity x-components seen by the caller
    std::vector<float> m_v_out;                     // output mean velocity y-components seen by the caller
    std::vector<float> m_d_out_;                    // output densities written by the simulation thread, swapped in by try_get_output
    std::vector<float> m_u_out_;                    // output mean velocity x-components written by the simulation thread
    std::vector<float> m_v_out_;                    // output mean velocity y-components written by the simulation thread
    std::vector<float> m_wall_padded;               // host staging copy of the wall with a periodic halo
    std::atomic<Output_state> m_output_state{Output_state::Idle};   // current output state
    std::atomic<bool> m_stopping{false};            // indicates if stopping has been requested
    std::atomic<bool> m_paused{false};              // indicates if the simulation is paused
    std::atomic<bool> m_wall_changed{false};        // set when m_wall_padded has changes not yet uploaded to the device
    std::mutex m_wall_mutex;                        // guards m_wall_padded
    std::mutex m_wake_mutex;                        // mutex for m_wake_cv
    std::condition_variable m_wake_cv;              // wakes the simulation thread while it waits for an output request, new walls or stop

    void wake();                                    // wakes the simulation thread
    void update_output();                           // copies the output from the device to the host and marks it ready
    void update_walls();                            // uploads the staged wall array to the device
    void interact();                                // launches the interaction kernel (and starts output when due)
    void step();                                    // performs a single simulation step
};

#endif // SYSTEM_H