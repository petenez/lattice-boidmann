#ifndef GUI_H
#define GUI_H

#include <SFML/Graphics.hpp>
#include <chrono>
#include <cstdint>
#include <future>
#include <limits>
#include <vector>
#include <string>

#include "System.h"

//########################################################################################################
// GUI class for handling the graphical user interface of the simulation.
//########################################################################################################
class GUI {
public:
    GUI(const int p_width, const int p_height, const std::string& p_title, System& p_system);
    void run();
    
private:
    typedef std::chrono::time_point<std::chrono::steady_clock, std::chrono::duration<double>> time_point;
    time_point m_time_prev;
    const int m_width;
    const int m_height;
    const int m_fps = 60;
    int m_radius = 25;
    int m_x = std::numeric_limits<int>::lowest();
    int m_y = std::numeric_limits<int>::lowest();
    std::vector<float> m_wall;
    std::future<void> m_future;
    System& m_system;
    sf::RenderWindow m_window;
    std::vector<std::uint8_t> m_pixels;
    sf::Image m_image;
    sf::Texture m_texture;
    sf::Sprite m_sprite;

    bool paint_walls(const bool p_is_draw);
    void reset_walls();
    bool is_all_walls();
    void set_all_walls();
    std::vector<int> get_wall_edges();
    void propagate_walls();
    void update_walls();
    void refresh();
    void update_pixels();
};

#endif // GUI_H