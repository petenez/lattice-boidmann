#ifndef SYSTEM_H
#define SYSTEM_H

#include <vector>
#include <utility>
#include <memory>
#include <atomic>
#include <mutex>
#include <condition_variable>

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
// simulation model.
//########################################################################################################
class System {
public:
    System(const int p_width, const int p_height, const int p_size);
    System(const System&) = delete;
    System& operator=(const System&) = delete;

    void request_output();                              // request the simulation to produce output
    bool try_get_output();                              // attempt to retrieve the simulation output if ready
    void pause();                                       // pause the simulation
    void resume();                                      // resume the simulation if paused
    bool is_paused() const;                             // check if the simulation is currently paused
    void stop();                                        // stop the simulation
    const std::vector<float>& get_density() const;      // get the current density field
    std::pair<const std::vector<float>&, const std::vector<float>&> get_uv() const; // get the current velocity field (u, v)
    void set_walls(const std::vector<float>& p_wall);   // set the wall configuration for the simulation
    void run();                                         // run the simulation loop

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

    const int m_width;                              // width of the simulation grid
    const int m_height;                             // height of the simulation grid
    const int m_size;                               // side length of the velocity distributions
    static constexpr int m_steps_per_frame = 1;     // number of simulation steps between consecutive output frames
    static_assert(m_steps_per_frame >= 1, "System: m_steps_per_frame must be at least 1.");
    int m_steps_until_output = 0;                   // only used by the simulation thread; output is due when <= 0
    dev_ptr<float> m_state;                         // main state array
    dev_ptr<float> m_state_;                        // auxiliary state array
    dev_ptr<float> m_wall;                          // wall array
    dev_ptr<float> m_d;                             // density field
    dev_ptr<float> m_u;                             // velocity field x-component
    dev_ptr<float> m_v;                             // velocity field y-component
    dev_ptr<curandStatePhilox4_32_10_t> m_rngs;     // random number generator states for each grid cell
    std::vector<float> m_d_out;                     // output density field
    std::vector<float> m_u_out;                     // output velocity field x-component
    std::vector<float> m_v_out;                     // output velocity field y-component
    std::vector<float> m_d_out_;                    // auxiliary output density field
    std::vector<float> m_u_out_;                    // auxiliary output velocity field x-component
    std::vector<float> m_v_out_;                    // auxiliary output velocity field y-component
    std::vector<float> m_wall_padded;               // wall data with a periodic halo
    std::atomic<Output_state> m_output_state{Output_state::Idle};   // current output state
    std::atomic<bool> m_stopping{false};            // indicates if the simulation is stopping
    std::atomic<bool> m_paused{false};              // indicates if the simulation is paused
    std::atomic<bool> m_wall_changed{false};        // indicates if the wall configuration has changed
    std::mutex m_wall_mutex;                        // guards m_wall_padded
    std::mutex m_wake_mutex;                        // guards the wake condition variable
    std::condition_variable m_wake_cv;              // wakes the simulation thread while it waits for an output request

    void wake();                                    // wakes the simulation thread
    void update_output();                           // updates the output fields
    void update_walls();                            // updates the wall configuration
    void interact();                                // handles interactions within the simulation
    void step();                                    // performs a single simulation step
};

#endif // SYSTEM_H