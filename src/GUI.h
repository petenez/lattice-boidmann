#ifndef GUI_H
#define GUI_H

#include <SFML/Graphics.hpp>
#include <chrono>
#include <cstdint>
#include <future>
#include <limits>
#include <vector>
#include <string>
#include <cstdio>

#include "System.h"

//////////////////////////////////////////////////////////////////////////////////////////////////////////
// GUI class for handling the graphical user interface of the simulation.
//////////////////////////////////////////////////////////////////////////////////////////////////////////
class GUI {
public:
    GUI(const int p_width, const int p_height, const std::string& p_title, System& p_system);
    ~GUI();
    void run();                                         // run the main GUI loop
    
private:
    typedef std::chrono::time_point<std::chrono::steady_clock, std::chrono::duration<double>> time_point;
    time_point m_time_prev;                             // previous time point for frame timing
    const int m_width;                                  // width of the window
    const int m_height;                                 // height of the window
    const int m_fps = 30;                               // target refresh rate of the window (frames per second)
    int m_radius = 25;                                  // radius for wall painting/wiping brush
    int m_x = std::numeric_limits<int>::lowest();       // x-coordinate of the mouse
    int m_y = std::numeric_limits<int>::lowest();       // y-coordinate of the mouse
    bool m_has_output = false;                          // whether the simulation has delivered at least one output
    std::vector<float> m_wall;                          // wall values (Manhattan distance map, 0 = no wall)
    std::future<void> m_future;                         // future of the simulation thread (System::run)
    System& m_system;                                   // reference to the simulation system
    sf::RenderWindow m_window;                          // SFML render window
    std::vector<std::uint8_t> m_pixels;                 // pixel buffer for the simulation output
    sf::Image m_image;                                  // SFML image for displaying the simulation output
    sf::Texture m_texture;                              // SFML texture for rendering the image
    sf::Sprite m_sprite;                                // SFML sprite for drawing the texture
    static constexpr int m_video_fps = 30;              // frame rate of recorded videos
    static constexpr bool m_record_from_start = true;   // whether recording starts immediately when the GUI runs
    FILE* m_ffmpeg = nullptr;                           // pipe to the ffmpeg process while recording, otherwise nullptr

    bool paint_walls(const bool p_is_draw);             // paint or wipe walls based on the mouse position and brush radius
    void reset_walls();                                 // reset all walls to indeterminate state
    bool is_all_walls();                                // check if all cells are wall
    void set_all_walls();                               // set all cells as wall
    std::vector<int> get_wall_edges();                  // get the edges of the walls
    void propagate_walls();                             // propagate and increment wall values inward layer-by-layer
    void update_walls();                                // handle wall painting input and send the walls to the system
    void refresh();                                     // collect new simulation output if available and redraw the window
    void update_pixels();                               // update the pixel buffer with the most recently retrieved output
    void start_recording();                             // start encoding the displayed simulation frames into a video file
    void stop_recording();                              // finish the video file
    void record_frame();                                // send the current pixel buffer to the encoder
};

#endif // GUI_H