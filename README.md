# Lattice Boidmann

An interactive, GPU-accelerated flocking simulation. It borrows the structure of the lattice Boltzmann method
(a distribution over discrete velocities in every cell, alternating *collision* and *streaming* steps) but
replaces the physics with boid-like behavior: boids align with their neighbors, pursue a preferred speed,
wander randomly and avoid soft walls that you paint with the mouse. This results in massive murmurations of
boids colliding with the walls and each other.

The simulation runs on an NVIDIA GPU (CUDA), the window and input use SFML, and the frames you see can be
recorded to an H.264 video through ffmpeg.

## Demos

* An empty system - boids flock freely from a random initial state in the absence of any walls - https://youtu.be/YsWUwQAaOqM?si=vpM8UCmBnr1-fSp_ .
* Box walls system - boids start out with a random initial state within a box - https://youtu.be/K_w56P-O8Ek?si=2FsMH-cH0CcuRPLM .
* A forest - boids start out with a random initial state within a forest - https://youtu.be/JNNPJIEEg4Q?si=J4Df5O5CGWlNwnnN .
* Tesla valve - boids end up in a Tesla valve whose direction is changed midway through the simulation - https://www.youtube.com/watch?v=V4BGr02Cdl4 .
* Miscellaneous - the walls are edited interactively and the boids flock around them - https://youtu.be/NyB0eU-yu24?si=zCQTeHuuY2TsREjN .

## The model

**State.** The system is a `width * height` grid of cells with periodic boundaries (it wraps around in both
directions). Every cell holds a discrete 2D velocity distribution: a `size * size` array `f(u, v)` over the
integer velocities `u, v` in `[-size/2, size/2]`, limited to a disc (`u² + v² < (size/2)²`). `f(u, v)` is the
density of boids in that cell with velocity `(u, v)`. The sum of `f` over a cell is the cell's mass
(or local density on the larger grid of cells); the first moments divided by the mass
give the cell's mean velocity.

**One step** consists of two parts, as in lattice Boltzmann:

1. **Interaction** (like collision), computed independently in every cell. With `m` the cell mass and
   ***`u_mean`*** the cell's mean velocity, the distribution is transformed by
   1. *alignment*: it is shrunk in velocity space towards ***`u_mean`*** by the factor `c_shrink = 0.75`, so the
      boids in a cell become more similar in velocity,
   2. *speed pursuit*: it is translated radially (along the mean velocity) with a step of
      `c_trans = 0.25` times the difference between the goal speed `vel_goal = π` and the current mean speed, so
      the mean speed is pulled towards the goal speed,
   3. *noise*: it is translated by a small random vector (uniform direction, magnitude `0.5·|N(0,1)|`),
   4. *wall avoidance*: it is translated against the gradient of the wall field, so boids are pushed out of
      walls.

   The transformation is applied as a backward (semi-Lagrangian) resampling: for each destination velocity
   the source velocity is computed and the distribution is sampled there with bilinear interpolation
   (zero outside the disc). The result is renormalized to preserve the cell mass. If a cell loses all its mass
   in the process, the mass is put at zero velocity.
2. **Transport** (like streaming): density at velocity `(u, v)` moves `(u, v)` cells, i.e.
   `f_new(cell, u, v) = f_old(cell - (u, v), u, v)`.

**Walls** are a distance map: a free pixel is `0`, the edge pixels of a wall are `1`, and the value grows by
one for every layer deeper into the wall (Manhattan distance). Boids only feel the gradient of this map,
so walls are "soft": boids can penetrate slightly into the walls before being pushed out, and they can even "tunnel"
through thin walls.

**Initial state.** Every velocity slot inside the disc gets a random density in `(0, 1]`.

**Output.** The program shows the per-cell density and mean velocity. Pixel color: hue is the direction of the
mean velocity, saturation grows with speed and density, brightness grows with density and is raised on wall
pixels and inside the paint brush circle.

## Using the program

Starting the program opens a `1000 * 1000` window and starts the simulation immediately. Recording to a video
is on by default (see below).

| Input | Action |
|---|---|
| Left mouse button (hold) | paint walls under the brush |
| Right mouse button (hold) | wipe walls under the brush |
| Mouse wheel | grow / shrink the brush (changes by about 10 % per notch; minimum radius 5) |
| `Space` | pause / resume the simulation (painting still works while paused, but those frames are not recorded) |
| `R` | start / stop recording |
| Close the window | stop the simulation and finish any recording |

**Recording.** The displayed frames are piped to `ffmpeg` and encoded with `libx264` (`-preset veryfast
-crf 20`, `yuv420p`, 30 fps) into `%USERPROFILE%\Videos\LBM\lbm_<date>_<time>_<ms>.mp4`. Only newly produced
simulation outputs are recorded, so frames are evenly spaced in simulation time and nothing is duplicated while
paused. `ffmpeg` must be on the `PATH` of the process that starts the program (restart VS Code after installing
it). If it is missing, an error is printed and the simulation keeps running without recording. The window width
and height must be even. The brush circle is part of the picture and appears in the video.

**Settings** are compile-time constants:

| Setting | Where | Default |
|---|---|---|
| grid width, height, velocity-space size | `main.cpp` | `1000`, `1000`, `13` (only `11` and `13` are supported) |
| simulation steps per output frame | `m_steps_per_frame` in `System.h` | `1` |
| window refresh rate | `m_fps` in `GUI.h` | `30` |
| video frame rate | `m_video_fps` in `GUI.h` | `30` |
| start recording immediately | `m_record_from_start` in `GUI.h` | `true` |

With more than one step per frame, the picture only changes when a new output arrives, while the window stays
responsive (the brush and walls keep working in between).

Limits: the height is at most 65535 (CUDA grid dimension), and the padded state must fit 32-bit indexing
(`(width + size - 1)·(height + size - 1)·size² < 2³¹`). At the default size the state needs about 1.4 GB of GPU
memory (two buffers of 169 floats per cell).

## Code structure

| File | Contents |
|---|---|
| `src/main.cpp` | creates the `System` and the `GUI` with the grid size and runs the GUI |
| `src/System.h`, `src/System.cu` | the simulation: CUDA kernels and the `System` class that owns the GPU memory and the simulation loop |
| `src/GUI.h`, `src/GUI.cpp` | the SFML window, wall painting, rendering of the output and video recording |
| `CMakeLists.txt` | CMake project (C++17 and CUDA, links SFML and OpenMP) |
| `build-ninja.bat` | configures and builds with Ninja; used by the VS Code tasks |
| `.vscode/` | build tasks and launch configurations |

### System (`System.h`, `System.cu`)

The state is stored in two device buffers (`m_state`, `m_state_`), indexed
`size²·(width_pad·j + i) + size·l + k` for cell `(i, j)` and velocity slot `(k, l)`. The grid is padded by
`size/2` cells on each side (a periodic halo used by transport), so the slots outside the velocity disc are
always zero. A step is four kernel launches:

| Kernel | Role |
|---|---|
| `k_interact` | the interaction. One block per cell, `size * size` threads (one per velocity slot). Uses `cub` block reductions for the mass and mean velocity and `k_interpolate` for the resampling. When an output is due it also writes the cell density and mean velocity |
| `k_update_boundaries` | copies the edge cells into the periodic halo |
| `k_transport` | streaming into the second buffer; afterwards the buffers are swapped |
| `k_initialize_state`, `k_initialize_rngs` | initial state and one cuRAND (Philox) generator per cell |

Device memory is held by `dev_ptr<T>` (a `std::unique_ptr` with a `cudaFree` deleter), so cleanup is automatic
even if the constructor throws. Errors from the CUDA runtime are turned into exceptions by `CUDA_CHECK`.

### Threads and communication

The GUI runs on the main thread. The simulation runs on its own thread (`System::run`, started with
`std::async`). They communicate only through the public methods of `System`:

| Method | Purpose |
|---|---|
| `request_output()`, `try_get_output()` | ask for a frame and collect it later without blocking |
| `get_density()`, `get_uv()` | the most recently collected output |
| `set_walls()` | hand over a new wall map |
| `pause()`, `resume()`, `is_paused()`, `stop()` | control the simulation |

* **Output** is a small state machine kept in one atomic: `Idle -> Requested -> Processing -> Ready -> Idle`.
  The GUI makes the first and last transition, the simulation the middle ones. When an output is due,
  `k_interact` writes the density and mean velocity of the state at the *start* of that step into device
  buffers, which are copied to the host after the step. The host arrays are double buffered and swapped in by
  `try_get_output()`, so the arrays the GUI reads never change underneath it.
* **Steps per frame.** The simulation counts steps and produces an output every `m_steps_per_frame` steps. If
  one is due but has not been requested, the simulation waits (on a condition variable, so it still reacts to
  new walls and to `stop()`) instead of running ahead. The spacing between outputs is therefore exact.
* **Walls.** The GUI keeps the wall map (`m_wall`) and recomputes the distance layers after every change
  (`reset_walls`, `get_wall_edges`, `propagate_walls`, all OpenMP-parallel). `System::set_walls` pads it with a
  periodic halo on the host and stages it behind a mutex, and the simulation thread uploads it before its next
  step. The GUI never waits for the simulation.
* **Pause and stop** are atomic booleans checked by the simulation loop.

### GUI (`GUI.h`, `GUI.cpp`)

`GUI::run` handles window events, calls `update_walls` (painting) and `refresh` once per iteration. `refresh`
collects new output if available, requests the next one, converts the output into the pixel buffer
(`update_pixels`, OpenMP) and draws it. It sleeps to hold the target frame rate and throws if the simulation
thread has died. Recording (`start_recording`, `record_frame`, `stop_recording`) pipes the pixel buffer to an
`ffmpeg` process opened with `_popen`.

## Building and running

Requirements (Windows): Visual Studio 2022 (MSVC, with its bundled CMake and Ninja), the CUDA Toolkit, SFML 3.x,
an NVIDIA GPU, and `ffmpeg` for recording. The paths in `build-ninja.bat` (Visual Studio, CUDA 13.1,
`C:/Libraries/SFML-3.1.0`) and the CUDA architecture (`-DCMAKE_CUDA_ARCHITECTURES=75`) are specific to the
development machine; edit them for yours. The architecture should match your GPU (75 works on newer GPUs through
PTX, at a one-time JIT cost at start-up).

* **From VS Code:** the run configurations *Run LBM (Release)* and *Debug LBM* first run the matching build
  task (`build-ninja.bat Release` / `Debug`) and then start the program.
* **From a command prompt:** run `build-ninja.bat Release` (or `Debug`), then
  `build-ninja-Release\LBM.exe`.

The first build configures a `build-ninja-<config>` folder; later builds only recompile what changed. Ninja is
used rather than the Visual Studio generator because it tracks header dependencies of `.cu` files: after a header
edit the Visual Studio generator may leave `System.cu` stale, and a layout mismatch between it and the other
files is undefined behavior. If you edit `CMakeLists.txt` options or the paths in `build-ninja.bat`, delete the
matching `build-ninja-*` folder to reconfigure.

## Performance

Measured on an RTX A3000 Laptop GPU with the default `1000 * 1000`, `size = 13`:
a step takes about 28-31 ms (30-36 steps/s), of which `k_interact` is about 75 %, `k_transport` about
5.8 ms and `k_update_boundaries` about 1 ms. Producing an output adds about 1.6 ms. At this size the
simulation, not the GUI, limits the frame rate. The interaction kernel is limited by latency and
synchronization (many block-wide reductions per cell) rather than by memory bandwidth, so it is the place to
look for speed-ups: fewer barriers through warp-shuffle reductions, and fusing transport into the interaction
by gathering from neighboring cells into the second buffer. However, speed is not what limits this model; memory
is. Every cell stores a complete 2D velocity distribution, so the memory use is a large multiple of the number of
cells. It grows linearly with the system size, but with such a large multiplier the GPU memory runs out while the
simulation is still fast enough to be comfortable to watch. A GPU with more memory would only allow proportionally
larger systems, and it would also run them considerably faster, so further optimization of the kernels is not a
priority. An even more coarse-grained version of the model is planned for gigavoxel-sized 3D systems.
