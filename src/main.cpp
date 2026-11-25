#include <exception>
#include <iomanip>
#include <iostream>
#include <string>

#include "System.h"
#include "GUI.h"

//########################################################################################################
// Main function for the interactive Lattice Boidmann simulation.
//########################################################################################################
int main() {
    std::cout << std::fixed << std::setprecision(15);

    const int width = 1000;
    const int height = 1000;
    const int size = 13;
    const std::string title = "Lattice Boidmann";

    try {
        System system(width, height, size);
        GUI gui(width, height, title, system);
        gui.run();
    } catch(const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }

    return 0;
}