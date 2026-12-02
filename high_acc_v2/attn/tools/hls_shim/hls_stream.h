// hls_stream.h - host-side stand-in for hls::stream (unbounded FIFO, like C simulation).
// In C simulation every function of a DATAFLOW region runs to completion in program order, so
// a producer has already written everything its consumer reads.  Reading an empty stream is a
// bug (RTL would hang); the shim aborts with a message.
#ifndef QW_SHIM_HLS_STREAM_H
#define QW_SHIM_HLS_STREAM_H

#include <deque>
#include <stdio.h>
#include <stdlib.h>
#include <string>

namespace hls {
template <typename T, int DEPTH = 0>
class stream {
    std::deque<T> q_;
    std::string name_;

public:
    stream() : name_("?") {}
    explicit stream(const char *n) : name_(n) {}
    void write(const T &v) { q_.push_back(v); }
    T read() {
        if (q_.empty()) {
            fprintf(stderr, "hls shim: read from empty stream '%s' (would hang in RTL)\n", name_.c_str());
            abort();
        }
        T v = q_.front();
        q_.pop_front();
        return v;
    }
    bool empty() const { return q_.empty(); }
    size_t size() const { return q_.size(); }
    ~stream() {
        if (!q_.empty())
            fprintf(stderr, "hls shim: stream '%s' destroyed with %zu unread elements\n", name_.c_str(), q_.size());
    }
};
}  // namespace hls

#endif
