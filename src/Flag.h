#ifndef FLAG_H
#define FLAG_H

#include <condition_variable>
#include <mutex>

class Flag {
public:
    void set() {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_state = true;
    }

    void unset() {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_state = false;
        }
        m_cv.notify_all();
    }

    bool is_set() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_state;
    }

    // Blocks until the flag is unset.
    void wait_unset() {
        std::unique_lock<std::mutex> lock(m_mutex);
        m_cv.wait(lock, [this] { return !m_state; });
    }

private:
    bool m_state = false;
    mutable std::mutex m_mutex;
    std::condition_variable m_cv;
};

#endif // FLAG_H