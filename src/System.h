#ifndef SYSTEM_H
#define SYSTEM_H

#include <vector>
#include <utility>

#include "Flag.h"

struct curandStatePhilox4_32_10;
typedef struct curandStatePhilox4_32_10 curandStatePhilox4_32_10_t;

//########################################################################################################
// System class for managing the Lattice Boidmann simulation. See the readme for more details on the
// simulation model..
//########################################################################################################
class System {
public:
    System(const int p_width, const int p_height, const int p_size);
    ~System() noexcept;

    System(const System&) = delete;
    System& operator=(const System&) = delete;

    Flag& get_flag_output_requested();
    Flag& get_flag_output_ready();
    Flag& get_flag_input_available();
    Flag& get_flag_pause_requested();
    Flag& get_flag_stop_requested();
    const std::vector<float>& get_density() const;
    std::pair<const std::vector<float>&, const std::vector<float>&> get_uv() const;
    void set_walls(const std::vector<float>& p_wall);
    void run();

private:
    const int m_width;
    const int m_height;
    const int m_size;
    float* m_state = nullptr;
    float* m_state_ = nullptr;
    float* m_wall = nullptr;
    float* m_wall_in = nullptr;
    float* m_d = nullptr;
    float* m_u = nullptr;
    float* m_v = nullptr;
    curandStatePhilox4_32_10_t* m_rngs = nullptr;
    std::vector<float> m_d_out;
    std::vector<float> m_u_out;
    std::vector<float> m_v_out;
    Flag m_flag_output_requested;
    Flag m_flag_output_in_progress;
    Flag m_flag_output_ready;
    Flag m_flag_input_available;
    Flag m_flag_pause_requested;
    Flag m_flag_stop_requested;

    void update_output();
    void update_walls();
    void interact();
    void step();
    void free_device_memory() noexcept;
};

#endif // SYSTEM_H