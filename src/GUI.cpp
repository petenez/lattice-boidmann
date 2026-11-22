#include "GUI.h"

#include <iostream>
#include <thread>
#include <future>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <set>
#include <algorithm>
#include <chrono>

GUI::GUI(const int p_width, const int p_height, const std::string& p_title, System& p_system)
    :
    m_width(p_width),
    m_height(p_height),
    m_p(p_width*p_height),
    m_system(p_system),
    m_window(sf::VideoMode({static_cast<unsigned int>(p_width), static_cast<unsigned int>(p_height)}, 32), p_title),
    m_pixels(p_width*p_height*4),
    m_sprite(m_texture)
{}

int GUI::neighbor4(const int p_xy, const int p_n) {
    const int dx[4] = {1, 0, -1, 0};
    const int dy[4] = {0, 1, 0, -1};
    const int x = p_xy%m_width;
    const int y = p_xy/m_width;
    return p_xy + dx[p_n] + ((x + dx[p_n] < 0) - (x + dx[p_n] >= m_width))*m_width + dy[p_n]*m_width + ((y + dy[p_n] < 0) - (y + dy[p_n] >= m_height))*m_height*m_width;
}

int GUI::neighbor8(const int p_xy, const int p_n) {
    const int dx[8] = {1, 1, 0, -1, -1, -1, 0, 1};
    const int dy[8] = {0, 1, 1, 1, 0, -1, -1, -1};
    const int x = p_xy%m_width;
    const int y = p_xy/m_width;
    return p_xy + dx[p_n] + ((x + dx[p_n] < 0) - (x + dx[p_n] >= m_width))*m_width + dy[p_n]*m_width + ((y + dy[p_n] < 0) - (y + dy[p_n] >= m_height))*m_height*m_width;
}

void GUI::update_obstacles() {
    bool is_left;
    if(sf::Mouse::isButtonPressed(sf::Mouse::Button::Left)) {
        is_left = true;
    }
    else if(sf::Mouse::isButtonPressed(sf::Mouse::Button::Right)) {
        is_left = false;
    }
    else {
        return;
    }
    bool modified = false;
    const sf::Vector2i mouse_pixel = sf::Mouse::getPosition(m_window);
    const sf::Vector2f mouse_position = m_window.mapPixelToCoords(mouse_pixel);
    int i_center = static_cast<int>(std::floor(mouse_position.x));
    int j_center = static_cast<int>(std::floor(mouse_position.y));
    i_center = std::min(std::max(i_center, 0), m_width - 1);
    j_center = std::min(std::max(j_center, 0), m_height - 1);
    const int i_min = i_center - std::min(m_radius, m_width/2);
    const int i_max = i_center + std::min(m_radius, m_width/2);
    const int j_min = j_center - std::min(m_radius, m_height/2);
    const int j_max = j_center + std::min(m_radius, m_height/2);
    if(is_left) {
        // set all set cells to -1
        #pragma omp parallel for
        for(int ij = 0; ij < m_width*m_height; ++ij) {
            if(m_p[ij] > 0.0f) {
                m_p[ij] = -1.0f;
                continue;
            }
        }
        // set all unset cells within radius to -1
        #pragma omp parallel for
        for(int v = j_min; v <= j_max; ++v) {
            const int j = v < 0 ? v + m_height : (v >= m_height ? v - m_height : v);
            int dj = j - j_center;
            dj = dj > m_height/2 ? dj - m_height : (dj < -m_height/2 ? dj + m_height : dj);
            for(int u = i_min; u <= i_max; ++u) {
                const int i = u < 0 ? u + m_width : (u >= m_width ? u - m_width : u);
                const int ij = m_width*j + i;
                if(m_p[ij] == -1.0f) {
                    continue;
                }
                int di = i - i_center;
                di = di > m_width/2 ? di - m_width : (di < -m_width/2 ? di + m_width : di);
                if(di*di + dj*dj > m_radius*m_radius) {
                    continue;
                }
                m_p[ij] = -1.0f;
                modified = true;
            }
        }
        // check if all cells are set to -1
        int nonnegatives = 0;
        #pragma omp parallel for reduction(+: nonnegatives)
        for(int ij = 0; ij < m_width*m_height; ++ij) {
            if(m_p[ij] != -1.0f) {
                nonnegatives = 1;
            }
        }
        if(nonnegatives == 0) {
            // set all cells to 1
            #pragma omp parallel for
            for(int ij = 0; ij < m_width*m_height; ++ij) {
                m_p[ij] = 1.0f;
            }
        }
        // find edge cells
        std::vector<int> curr;
        #pragma omp parallel
        {
            std::vector<int> curr_local;
            #pragma omp for
            for(int ij = 0; ij < m_width*m_height; ++ij) {
                if(m_p[ij] != -1.0f) {
                    continue;
                }
                for(int n = 0; n < 4; ++n) {
                    const int ij_ = neighbor4(ij, n);
                    if(m_p[ij_] == 0.0f) {
                        m_p[ij] = 1.0f;
                        curr_local.push_back(ij);
                        break;
                    }
                }
            }
            #pragma omp critical
            {
                curr.insert(curr.end(), curr_local.begin(), curr_local.end());
            }
        }
        // increment potential layer by layer
        int step = 2;
        while(curr.size() > 0) {
            std::vector<int> next;
            #pragma omp parallel
            {
                std::vector<int> next_local;
                #pragma omp for
                for(int idx = 0; idx < curr.size(); ++idx) {
                    const int ij = curr[idx];
                    for(int n = 0; n < 4; ++n) {
                        const int ij_ = neighbor4(ij, n);
                        if(m_p[ij_] == -1.0f) {
                            // The following two lines could result in a race condition but I haven't seen issues yet...
                            m_p[ij_] = step;
                            next_local.push_back(ij_);
                        }
                    }
                }
                #pragma omp critical
                {
                    next.insert(next.end(), next_local.begin(), next_local.end());
                }
            }
            std::swap(curr, next);
            step++;
        }
    }
    else {
        // set all set cells to -1
        #pragma omp parallel for
        for(int ij = 0; ij < m_width*m_height; ++ij) {
            if(m_p[ij] > 0.0f) {
                m_p[ij] = -1.0f;
                continue;
            }
        }
        // set all set cells within radius to 0
        #pragma omp parallel for
        for(int v = j_min; v <= j_max; ++v) {
            const int j = v < 0 ? v + m_height : (v >= m_height ? v - m_height : v);
            int dj = j - j_center;
            dj = dj > m_height/2 ? dj - m_height : (dj < -m_height/2 ? dj + m_height : dj);
            for(int u = i_min; u <= i_max; ++u) {
                const int i = u < 0 ? u + m_width : (u >= m_width ? u - m_width : u);
                const int ij = m_width*j + i;
                if(m_p[ij] == 0.0f) {
                    continue;
                }
                int di = i - i_center;
                di = di > m_width/2 ? di - m_width : (di < -m_width/2 ? di + m_width : di);
                if(di*di + dj*dj > m_radius*m_radius) {
                    continue;
                }
                m_p[ij] = 0.0f;
                modified = true;
            }
        }
        // find edge cells
        std::vector<int> curr;
        #pragma omp parallel
        {
            std::vector<int> curr_local;
            #pragma omp for
            for(int ij = 0; ij < m_width*m_height; ++ij) {
                if(m_p[ij] != -1.0f) {
                    continue;
                }
                for(int n = 0; n < 4; ++n) {
                    const int ij_ = neighbor4(ij, n);
                    if(m_p[ij_] == 0.0f) {
                        m_p[ij] = 1.0f;
                        curr_local.push_back(ij);
                        break;
                    }
                }
            }
            #pragma omp critical
            {
                curr.insert(curr.end(), curr_local.begin(), curr_local.end());
            }
        }
        // increment potential layer by layer
        int step = 2;
        while(curr.size() > 0) {
            std::vector<int> next;
            #pragma omp parallel
            {
                std::vector<int> next_local;
                #pragma omp for
                for(int idx = 0; idx < curr.size(); ++idx) {
                    const int ij = curr[idx];
                    for(int n = 0; n < 4; ++n) {
                        const int ij_ = neighbor4(ij, n);
                        if(m_p[ij_] == -1.0f) {
                            // The following two lines could result in a race condition but I haven't seen issues yet...
                            m_p[ij_] = step;
                            next_local.push_back(ij_);
                        }
                    }
                }
                #pragma omp critical
                {
                    next.insert(next.end(), next_local.begin(), next_local.end());
                }
            }
            std::swap(curr, next);
            step++;
        }
    }
    if(!modified) {
        return;
    }
    m_system.get_flag_input_available().wait_unset();
    m_system.set_input(m_p);
    m_system.get_flag_input_available().set();
    if(m_system.get_flag_stop_requested().is_set()) {
        m_system.get_flag_input_available().unset();
    }
}

void GUI::run() {
    m_future = std::async(std::launch::async, &System::run, &m_system);

    try {
        refresh();
        bool space_held = false;
        while(m_window.isOpen()) {
            while(const auto event = m_window.pollEvent()) {
                if(event->is<sf::Event::Closed>()) {
                    m_system.get_flag_stop_requested().set();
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
                    if(key->code == sf::Keyboard::Key::Space && !space_held) {
                        space_held = true;
                        Flag& flag_pause = m_system.get_flag_pause_requested();
                        if(flag_pause.is_set()) {
                            flag_pause.unset();
                        }
                        else {
                            flag_pause.set();
                        }
                    }
                }
                if(const auto* key = event->getIf<sf::Event::KeyReleased>()) {
                    if(key->code == sf::Keyboard::Key::Space) {
                        space_held = false;
                    }
                }
            }
            if(m_window.isOpen()) {
                update_obstacles();
                refresh();
            }
        }
    } catch(...) {
        m_system.get_flag_stop_requested().set();
        m_window.close();
        if(m_future.valid()) {
            m_future.wait();
        }
        throw;
    }

    m_system.get_flag_stop_requested().set();
    if(m_future.valid()) {
        m_future.get();
    }
}

void GUI::refresh() {
    time_point now = std::chrono::steady_clock::now();
    std::chrono::microseconds elapsed = std::chrono::duration_cast<std::chrono::microseconds>(now - m_time_prev);
    //std::cout << std::round(1.0e6/elapsed.count()) << " fps" << std::endl;
    m_time_prev = now;

    const sf::Vector2i mouse_pixel = sf::Mouse::getPosition(m_window);
    const sf::Vector2f mouse_position = m_window.mapPixelToCoords(mouse_pixel);
    m_x = static_cast<int>(std::round(mouse_position.x));
    if(m_x < 0 || m_x >= m_width) m_x = std::numeric_limits<int>::lowest();
    m_y = static_cast<int>(std::round(mouse_position.y));
    if(m_y < 0 || m_y >= m_height) m_y = std::numeric_limits<int>::lowest();

    // request and wait for output
    if(!m_system.get_flag_pause_requested().is_set()) {
        m_system.get_flag_output_requested().set();
        while(!m_system.get_flag_output_ready().is_set()) {
            if(m_future.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
                m_future.get(); // Rethrows any simulation exception.
                throw std::runtime_error("Simulation stopped before producing output.");
            }
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        m_system.get_flag_output_ready().unset();
    }

    // do actual refreshing
    update_pixels();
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

void GUI::update_pixels() {
    const std::vector<float>& d = m_system.get_density();
    const auto& [u, v] = m_system.get_velocity();
    double mass = 0.0;
    double vel_mean = 0.0;
    // for debugging
    //double pu = 0.0;
    //double pv = 0.0;
    #pragma omp parallel for reduction(+:mass, vel_mean/*, pu, pv*/)
    for(int ij = 0; ij < d.size(); ++ij) {
        mass += d[ij];
        // for debugging
        //pu += d[ij]*u[ij];
        //pv += d[ij]*v[ij];
        vel_mean += d[ij]*sqrt(u[ij]*u[ij] + v[ij]*v[ij]);
    }
    //std::cout << "mass per cell = " << mass/d.size() << std::endl;
    const double _vel_mean = mass/vel_mean;
    const double _2pi = 0.5/M_PI;
    const double _d_mean = d.size()/mass;
    #pragma omp parallel for
    for(int j = 0; j < m_height; ++j) {
        int dj = j - m_y;
        dj = dj < -m_height/2 ? dj + m_height : (dj > m_height/2 ? dj - m_height : dj);
        for(int i = 0; i < m_width; ++i) {
            int di = i - m_x;
            di = di < -m_width/2 ? di + m_width : (di > m_width/2 ? di - m_width : di);
            bool is_inside = (di*di + dj*dj <= m_radius*m_radius);
            int ij = j*m_width + i;
            int var_i;
            double var_h, var_1, var_2, var_3, var_r, var_g, var_b;
            const double H = std::fmod(std::atan2(v[ij], u[ij])*_2pi + 0.5, 1.0);
            //const double S = std::tanh(0.333*std::sqrt(u[ij]*u[ij] + v[ij]*v[ij])*_vel_mean*(d[ij]*_d_mean*(m_p[ij] > 0.0f) + (m_p[ij] == 0.0f)));
            const double S = std::tanh(0.333*std::sqrt(u[ij]*u[ij] + v[ij]*v[ij])*_vel_mean)*std::tanh(2.0*d[ij]*_d_mean);
            const double V = std::tanh(0.333*d[ij]*_d_mean + 0.5*(m_p[ij] > 0.0f) + 0.25*is_inside);
            //const double V = std::tanh(0.333*d[ij]*_d_mean + 0.025*m_p[ij]);
            if(S == 0) {
                m_pixels[4*ij + 0] = (int)(255.0*V);
                m_pixels[4*ij + 1] = (int)(255.0*V);
                m_pixels[4*ij + 2] = (int)(255.0*V);
                m_pixels[4*ij + 3] = 255;
            }
            else {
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