#include "GUI.h"

#include <iostream>
#include <thread>
#include <future>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <memory>

namespace {
    //####################################################################################################
    // Wraps an index around the given dimension for periodic boundary conditions.
    //
    // Parameters:
    // - p_i: The index to wrap.
    // - p_dimension: The size of the dimension.
    //
    // Returns the wrapped index within the range [0, p_dimension-1].
    //####################################################################################################
    inline int wrap(const int p_i, const int p_dimension) {
        return p_i < 0 ? p_i + p_dimension : (p_i >= p_dimension ? p_i - p_dimension : p_i);
    }

    //####################################################################################################
    // Gets the linear index of the nth neighbor to the current pixel. Takes periodic boundary conditions into
    // account.
    //
    // Parameters:
    // - p_ij: The linear index of the current pixel.
    // - p_n: The direction index (0: right, 1: up, 2: left, 3: down).
    // - m_width: The width of the grid.
    // - m_height: The height of the grid.
    //
    // Returns the linear index of the nth neighboring pixel.
    //####################################################################################################
    inline int neighbor(const int p_ij, const int p_n, const int m_width, const int m_height) {
        // pixel offsets: right, up*, left, down*
        // * positive y axis points up, computer graphics is stupid.
        const int di[4] = {1, 0, -1, 0};
        const int dj[4] = {0, 1, 0, -1};
        const int i = p_ij%m_width + di[p_n];
        const int j = p_ij/m_width + dj[p_n];
        return m_width*wrap(j, m_height) + wrap(i, m_width);
    };
}

//########################################################################################################
// Constructor for the GUI class.
// 
// Parameters:
// - p_width: The width of the GUI window.
// - p_height: The height of the GUI window.
// - p_title: The title of the GUI window.
// - p_system: Reference to the system object associated with the GUI.
//########################################################################################################
GUI::GUI(const int p_width, const int p_height, const std::string& p_title, System& p_system)
    :
    m_width(p_width),
    m_height(p_height),
    m_wall(p_width*p_height),
    m_system(p_system),
    m_window(sf::VideoMode({static_cast<unsigned int>(p_width), static_cast<unsigned int>(p_height)}, 32), p_title),
    m_pixels(p_width*p_height*4),
    m_sprite(m_texture)
{
    m_window.setKeyRepeatEnabled(false);
}

//########################################################################################################
// Paints or wipes walls in the GUI.
//
// Parameters:
// - p_is_draw: If true, draw walls; if false, erase walls.
//
// Returns:
// - True if any pixels were modified, false otherwise.
//########################################################################################################
bool GUI::paint_walls(const bool p_is_draw) {
    bool draw = p_is_draw;
    bool wipe = !p_is_draw;
    float value = draw ? -1.0f : 0.0f;
    const sf::Vector2i mouse_pixel = sf::Mouse::getPosition(m_window);
    const sf::Vector2f mouse_position = m_window.mapPixelToCoords(mouse_pixel);
    int i_center = static_cast<int>(std::floor(mouse_position.x));
    int j_center = static_cast<int>(std::floor(mouse_position.y));
    // clamp the center coordinates to be within the window area
    i_center = std::min(std::max(i_center, 0), m_width - 1);
    j_center = std::min(std::max(j_center, 0), m_height - 1);
    // min expression keeps the paint area from overlapping with itself (periodic boundaries)
    const int i_min = i_center - std::min(m_radius, m_width/2);
    const int i_max = i_center + std::min(m_radius, m_width/2);
    const int j_min = j_center - std::min(m_radius, m_height/2);
    const int j_max = j_center + std::min(m_radius, m_height/2);
    bool modified = false;
    #pragma omp parallel for reduction(||: modified)
    for(int v = j_min; v <= j_max; ++v) {
        const int j = wrap(v, m_height);
        int dj = j - j_center;
        dj = wrap(dj + m_height/2, m_height) - m_height/2;
        for(int u = i_min; u <= i_max; ++u) {
            const int i = wrap(u, m_width);
            const int ij = m_width*j + i;
            if((draw && m_wall[ij] != 0.0f) || (wipe && m_wall[ij] == 0.0f)) {
                continue;   // pixel already in the desired state
            }
            int di = i - i_center;
            di = wrap(di + m_width/2, m_width) - m_width/2;
            if(di*di + dj*dj > m_radius*m_radius) {
                continue;   // pixel outside the paint radius
            }
            m_wall[ij] = value;
            modified = true;
        }
    }
    return modified;
}

//########################################################################################################
// Resets all wall pixels to indeterminate state.
//########################################################################################################
void GUI::reset_walls() {
    #pragma omp parallel for
    for(int ij = 0; ij < m_width*m_height; ++ij) {
        if(m_wall[ij] > 0.0f) {
            m_wall[ij] = -1.0f;
        }
    }
}

//########################################################################################################
// Checks if all pixels are set as wall.
//
// Returns:
// - True if all pixels are set, false otherwise.
//########################################################################################################
bool GUI::is_all_walls() {
    bool any_zeros = false;
    #pragma omp parallel for reduction(||: any_zeros)
    for(int ij = 0; ij < m_width*m_height; ++ij) {
        if(m_wall[ij] == 0.0f) {
            any_zeros = true;
        }
    }
    return !any_zeros;
}

//########################################################################################################
// Sets all pixels to 1.
//########################################################################################################
void GUI::set_all_walls() {
    #pragma omp parallel for
    for(int ij = 0; ij < m_width*m_height; ++ij) {
        m_wall[ij] = 1.0f;
    }
}

//########################################################################################################
// Gets the wall edge pixel indices. Also sets the edge pixels to 1.
//
// Returns:
// - A vector of the wall edge pixel indices.
//########################################################################################################
std::vector<int> GUI::get_wall_edges() {
    std::vector<int> curr;
    #pragma omp parallel
    {
        std::vector<int> curr_local;
        #pragma omp for
        // iterate over all pixels
        for(int ij = 0; ij < m_width*m_height; ++ij) {
            if(m_wall[ij] != -1.0f) {
                continue;   // skip non-wall pixels
            }
            // iterate over the current pixel's neighbors
            for(int n = 0; n < 4; ++n) {
                const int ij_ = neighbor(ij, n, m_width, m_height);
                if(m_wall[ij_] == 0.0f) {
                    m_wall[ij] = 1.0f;  // neighbor is non-wall --> current wall pixel is at edge
                    curr_local.push_back(ij);
                    break;  // current at edge --> done
                }
            }
        }
        #pragma omp critical
        {
            // merge threads' local vectors into the global vector
            curr.insert(curr.end(), curr_local.begin(), curr_local.end());
        }
    }
    return curr;
}

//########################################################################################################
// Propagates and increments wall pixel values inward layer by layer.
//########################################################################################################
void GUI::propagate_walls() {
    // find wall edge pixels first
    std::vector<int> curr = get_wall_edges();
    // iterate over the layers of wall pixels
    while(curr.size() > 0) {
        std::vector<int> next;
        #pragma omp parallel
        {
            std::vector<int> next_local;
            // iterate over the current layer
            #pragma omp for
            for(int idx = 0; idx < curr.size(); ++idx) {
                const int ij = curr[idx];
                // iterate over the current pixel's neighbors
                for(int n = 0; n < 4; ++n) {
                    const int ij_ = neighbor(ij, n, m_width, m_height);
                    if(m_wall[ij_] == -1.0f) {
                        // neighbor in indeterminate state --> next layer
                        // race condition possible in theory but apparently not in practice
                        m_wall[ij_] = m_wall[ij] + 1.0f;
                        next_local.push_back(ij_);
                    }
                }
            }
            #pragma omp critical
            {
                // merge threads' local vectors into the global vector
                next.insert(next.end(), next_local.begin(), next_local.end());
            }
        }
        // swap the next layer of pixels into curr
        std::swap(curr, next);
    }
}

//########################################################################################################
// Updates wall pixels based on user input and sends to the system. The wall pixel values form a Manhattan
// distance map from non-wall pixels.
//########################################################################################################
void GUI::update_walls() {
    bool is_draw;
    if(sf::Mouse::isButtonPressed(sf::Mouse::Button::Left)) {
        is_draw = true;
    }
    else if(sf::Mouse::isButtonPressed(sf::Mouse::Button::Right)) {
        is_draw = false;
    }
    else {
        return;
    }

    // draw or wipe walls
    if(!paint_walls(is_draw)) {
       return;  // early exit if no modifications
    }
    // set wall pixels to indeterminate state
    reset_walls();
    if(is_draw) {
        if(is_all_walls()) {    // if all pixels are wall
            set_all_walls();    // set all pixels to 1
        }
    }
    // propagate and increment wall pixel values inward layer by layer
    propagate_walls();

    // send the updated wall pixels to the system
    m_system.set_walls(m_wall);
}

//########################################################################################################
// Runs the GUI. Starts the simulation thread (System::run), starts recording if m_record_from_start is
// set, and then loops until the window is closed: handles window events (closing, brush size with the
// mouse wheel, Space to pause/resume, R to start/stop recording), sends painted walls to the system and
// refreshes the display. On exit, stops the simulation, waits for its thread and rethrows a GUI exception
// (after printing any simulation exception), or a simulation exception on normal exit.
//########################################################################################################
void GUI::run() {
    m_future = std::async(std::launch::async, &System::run, &m_system);

    try {
        if(m_record_from_start) {
            start_recording();
        }
        refresh();
        while(m_window.isOpen()) {
            while(const auto event = m_window.pollEvent()) {
                if(event->is<sf::Event::Closed>()) {
                    m_system.stop();
                    m_window.close();
                    break;
                }
                if(const auto* wheel = event->getIf<sf::Event::MouseWheelScrolled>()) {
                    if(wheel->wheel == sf::Mouse::Wheel::Vertical) {
                        if(wheel->delta > 0.f) {
                            m_radius = std::min(std::max(m_width, m_height), std::max(m_radius + 1, static_cast<int>(std::round(1.1*m_radius))));
                        }
                        else if(wheel->delta < 0.f) {
                            m_radius = std::max(5, std::min(m_radius - 1, static_cast<int>(std::round(m_radius/1.1))));
                        }
                    }
                }
                if(const auto* key = event->getIf<sf::Event::KeyPressed>()) {
                    if(key->code == sf::Keyboard::Key::Space) {
                        if(m_system.is_paused()) {
                            m_system.resume();
                        } else {
                            m_system.pause();
                        }
                    }
                    if(key->code == sf::Keyboard::Key::R) {
                        if(m_ffmpeg == nullptr) {
                            start_recording();
                        } else {
                            stop_recording();
                        }
                    }
                }
            }
            if(m_window.isOpen()) {
                update_walls();
                refresh();
            }
        }
    } catch(...) {
        m_system.stop();
        m_window.close();
        if(m_future.valid()) {
            try {
                m_future.get();
            } catch(const std::exception& error) {
                std::cerr << "Error: " << error.what() << std::endl;
            }
        }
        throw;
    }

    m_system.stop();
    if(m_future.valid()) {
        m_future.get();
    }
}

//########################################################################################################
// Refreshes the window once and then sleeps to hold the target frame rate. If a new simulation output
// has arrived, it is collected, the next output is requested and the frame is recorded (when recording).
// Never waits for the simulation: without new output the previous one is redrawn together with the
// paint circle at the mouse position. Nothing is drawn before the first output has arrived. Throws if the
// simulation thread has ended before delivering output.
//########################################################################################################
void GUI::refresh() {
    time_point now = std::chrono::steady_clock::now();
    std::chrono::microseconds elapsed = std::chrono::duration_cast<std::chrono::microseconds>(now - m_time_prev);
    m_time_prev = now;

    const sf::Vector2i mouse_pixel = sf::Mouse::getPosition(m_window);
    const sf::Vector2f mouse_position = m_window.mapPixelToCoords(mouse_pixel);
    m_x = static_cast<int>(std::round(mouse_position.x));
    if(m_x < 0 || m_x >= m_width) m_x = std::numeric_limits<int>::lowest();
    m_y = static_cast<int>(std::round(mouse_position.y));
    if(m_y < 0 || m_y >= m_height) m_y = std::numeric_limits<int>::lowest();

    // collect output if one has arrived and immediately request the next one: the output arrays stay
    // stable until the next successful try_get_output. Never wait, so the window stays responsive.
    bool fresh = false;     // whether a new simulation output arrived in this refresh
    if(!m_system.is_paused()) {
        if(m_system.try_get_output()) {
            m_has_output = true;
            fresh = true;
            m_system.request_output();
        }
        else if(m_future.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
            m_future.get(); // Rethrows any simulation exception.
            throw std::runtime_error("GUI::refresh: Simulation stopped before producing output.");
        }
    }

    // nothing to draw before the first output (the output arrays are still empty)
    if(!m_has_output) {
        m_system.request_output();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return;
    }

    // do actual refreshing
    update_pixels();
    if(fresh) {
        record_frame();     // only new outputs, so recorded frames are exactly one simulation output apart
                            // (every steps-per-frame simulation steps), with no duplicates while paused
    }
    m_image = sf::Image({static_cast<unsigned int>(m_width), static_cast<unsigned int>(m_height)}, m_pixels.data());
    if (!m_texture.loadFromImage(m_image)) {
        throw std::runtime_error("GUI::refresh: failed to load texture.");
    }
    m_sprite.setTexture(m_texture, true);
    m_window.clear();
    m_window.draw(m_sprite);
    m_window.display();

    // if not already, sleep until next frame is due
    now = std::chrono::steady_clock::now();
    elapsed = std::chrono::duration_cast<std::chrono::microseconds>(now - m_time_prev);
    long long sleep_duration = static_cast<long long>(1.0e6/m_fps - elapsed.count());
    if(sleep_duration > 0) {
        std::this_thread::sleep_for(std::chrono::microseconds(sleep_duration));
    }
}

//########################################################################################################
// Updates the pixel buffer from the most recently retrieved simulation output, the walls and the paint
// circle around the mouse. Pixel color is set as follows:
// - hue: direction of the per-cell mean velocity,
// - saturation: speed and density, each normalized by its mean over the grid,
// - brightness: density normalized by its mean, plus constant offsets for wall pixels and for pixels
//   inside the paint circle (which wraps around the periodic boundaries).
//########################################################################################################
void GUI::update_pixels() {
    // get densities and velocities from the system
    const std::vector<float>& d = m_system.get_density();
    const auto& [u, v] = m_system.get_uv();
    double mass = 0.0;
    double vel_mean = 0.0;
    // iterate over pixels to compute total mass and mean velocity
    #pragma omp parallel for reduction(+:mass, vel_mean)
    for(int ij = 0; ij < d.size(); ++ij) {
        mass += d[ij];
        vel_mean += d[ij]*sqrt(u[ij]*u[ij] + v[ij]*v[ij]);
    }
    // reciprocals
    const double _vel_mean = mass/vel_mean;
    const double _2pi = 0.5/M_PI;
    const double _d_mean = d.size()/mass;
    // iterate over pixels
    #pragma omp parallel for
    for(int j = 0; j < m_height; ++j) {
        int dj = j - m_y;
        dj = wrap(dj + m_height/2, m_height) - m_height/2;
        for(int i = 0; i < m_width; ++i) {
            int ij = j*m_width + i;
            int di = i - m_x;
            di = wrap(di + m_width/2, m_width) - m_width/2;
            bool is_inside = (di*di + dj*dj <= m_radius*m_radius);
            // pixel hue based on velocity direction
            const double H = std::fmod(std::atan2(v[ij], u[ij])*_2pi + 0.5, 1.0);
            // pixel saturation based on velocity magnitude and density
            const double S = std::tanh(0.333*std::sqrt(u[ij]*u[ij] + v[ij]*v[ij])*_vel_mean)*std::tanh(2.0*d[ij]*_d_mean);
            // pixel value (brightness) based on density, wall presence, and whether inside paint radius
            const double V = std::tanh(0.333*d[ij]*_d_mean + 0.5*(m_wall[ij] > 0.0f) + 0.25*is_inside);
            if(S == 0) {    // grayscale
                m_pixels[4*ij + 0] = (int)(255.0*V);
                m_pixels[4*ij + 1] = (int)(255.0*V);
                m_pixels[4*ij + 2] = (int)(255.0*V);
                m_pixels[4*ij + 3] = 255;
            }
            else {  // map HSV to RGB
                int var_i;
                double var_h, var_1, var_2, var_3, var_r, var_g, var_b;
                var_h = H*6;
                if (var_h == 6) var_h = 0;
                var_i = int(var_h);
                var_1 = V*(1 - S);
                var_2 = V*(1 - S*(var_h - var_i));
                var_3 = V*(1 - S*(1 - (var_h - var_i)));

                if      (var_i == 0) { var_r = V     ; var_g = var_3 ; var_b = var_1; }
                else if (var_i == 1) { var_r = var_2 ; var_g = V     ; var_b = var_1; }
                else if (var_i == 2) { var_r = var_1 ; var_g = V     ; var_b = var_3; }
                else if (var_i == 3) { var_r = var_1 ; var_g = var_2 ; var_b = V;     }
                else if (var_i == 4) { var_r = var_3 ; var_g = var_1 ; var_b = V;     }
                else                 { var_r = V     ; var_g = var_1 ; var_b = var_2; }

                m_pixels[4*ij + 0] = (int)(255.0*var_r);
                m_pixels[4*ij + 1] = (int)(255.0*var_g);
                m_pixels[4*ij + 2] = (int)(255.0*var_b);
                m_pixels[4*ij + 3] = 255;
            }
        }
    }
}

//########################################################################################################
// Destructor. Stops recording if it is active.
//########################################################################################################
GUI::~GUI() {
    stop_recording();
}

//########################################################################################################
// Starts recording the displayed simulation frames to a video file. The frames are piped as raw RGBA to
// an ffmpeg process, which encodes them into an H.264 mp4 file named lbm_<timestamp>.mp4 in the
// %USERPROFILE%\Videos\LBM folder. Requires an even window width and height and ffmpeg on the PATH. On
// failure, an error is printed and the simulation continues without recording.
//########################################################################################################
void GUI::start_recording() {
    if(m_ffmpeg != nullptr) {
        return;
    }
    if(m_width%2 != 0 || m_height%2 != 0) {
        std::cerr << "Recording requires an even window width and height.\n";
        return;
    }
    char* raw_profile = nullptr;
    size_t length = 0;
    _dupenv_s(&raw_profile, &length, "USERPROFILE");
    const std::unique_ptr<char, decltype(&std::free)> profile(raw_profile, &std::free);
    if(profile == nullptr) {
        std::cerr << "Recording failed: USERPROFILE is not set.\n";
        return;
    }
    const std::filesystem::path directory = std::filesystem::path(profile.get()) / "Videos" / "LBM";
    std::error_code error;
    std::filesystem::create_directories(directory, error);
    if(error) {
        std::cerr << "Recording failed: cannot create " << directory.string() << ": " << error.message() << "\n";
        return;
    }
    const auto now = std::chrono::system_clock::now();
    const std::time_t now_seconds = std::chrono::system_clock::to_time_t(now);
    const int milliseconds = static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count()%1000
    );
    std::tm local_time;
    localtime_s(&local_time, &now_seconds);
    char stamp[32];
    std::strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", &local_time);
    char millis[8];
    std::snprintf(millis, sizeof(millis), "_%03d", milliseconds);
    const std::filesystem::path file = directory / (std::string("lbm_") + stamp + millis + ".mp4");

    const std::string command =
        "ffmpeg -v error -y -f rawvideo -pix_fmt rgba -s " + std::to_string(m_width) + "x" + std::to_string(m_height)
        + " -framerate " + std::to_string(m_video_fps) + " -i - -c:v libx264 -preset veryfast -crf 20 -threads 4"
        + " -pix_fmt yuv420p \"" + file.string() + "\"";
    m_ffmpeg = _popen(command.c_str(), "wb");
    if(m_ffmpeg == nullptr) {
        std::cerr << "Recording failed: cannot start ffmpeg (is it on the PATH?).\n";
        return;
    }
    std::cout << "Recording to " << file.string() << std::endl;
}

//########################################################################################################
// Stops recording. Closes the pipe and waits for ffmpeg to finish writing the video file. Does nothing
// if not recording.
//########################################################################################################
void GUI::stop_recording() {
    if(m_ffmpeg != nullptr) {
        _pclose(m_ffmpeg);      // waits for ffmpeg to finish writing the file
        m_ffmpeg = nullptr;
        std::cout << "Recording finished." << std::endl;
    }
}

//########################################################################################################
// Sends the current pixel buffer to ffmpeg as one video frame. Does nothing if not recording. Stops
// recording if writing fails.
//########################################################################################################
void GUI::record_frame() {
    if(m_ffmpeg == nullptr) {
        return;
    }
    if(std::fwrite(m_pixels.data(), 1, m_pixels.size(), m_ffmpeg) != m_pixels.size()) {
        std::cerr << "Recording stopped: writing to ffmpeg failed (is ffmpeg on the PATH?).\n";
        stop_recording();
    }
}