#pragma once
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace privacy {
constexpr uint32_t width = 2560, height = 1440;
constexpr size_t bytes = width * height * 4;
constexpr uint64_t expiry_ms = 200;
struct Header {
    char magic[8];
    uint32_t w, h;
    uint64_t serial, timestamp;
};
struct Entry { uint64_t serial, timestamp; };
constexpr size_t slots = 4;
struct Directory {
    Header head;
    Entry entries[slots];
};
static_assert(sizeof(Directory) == 96);
constexpr size_t total = sizeof(Directory) + slots * bytes;

inline uint64_t now() {
#ifdef _WIN32
    return GetTickCount64();
#else
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
#endif
}

class Reader {
    const uint8_t *view = nullptr;
#ifdef _WIN32
    HANDLE mem = nullptr, guard = nullptr;
#else
    int fd = -1;
#endif
    std::string name;
    uint64_t last = 0, last_time = 0;

    bool connect() {
        if (name.empty()) return false;
#ifdef _WIN32
        const std::string base = "Local\\" + name;
        guard = OpenMutexA(SYNCHRONIZE | MUTEX_MODIFY_STATE, FALSE, (base + "-guard").c_str());
        if (!guard) return false;
        mem = OpenFileMappingA(FILE_MAP_READ, FALSE, base.c_str());
        if (mem)
            view = static_cast<const uint8_t *>(MapViewOfFile(mem, FILE_MAP_READ, 0, 0, total));
#else
        fd = open(("/dev/shm/" + name).c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
        struct stat st{};
        if (fd >= 0 && !fstat(fd,&st) && S_ISREG(st.st_mode) && st.st_size == total &&
            st.st_uid == geteuid() && (st.st_mode & 0077) == 0) {
            auto *p = mmap(nullptr, total, PROT_READ, MAP_SHARED, fd, 0);
            if (p != MAP_FAILED) view = static_cast<const uint8_t *>(p);
        }
#endif
        if (!view) disconnect();
        return view != nullptr;
    }

    void disconnect() {
#ifdef _WIN32
        if (view) UnmapViewOfFile(view);
        if (mem) CloseHandle(mem);
        if (guard) CloseHandle(guard);
        guard = mem = nullptr;
#else
        if (view) munmap(const_cast<uint8_t *>(view), total);
        if (fd >= 0) close(fd);
        fd = -1;
#endif
        view = nullptr;
        last = last_time = 0;
    }

    bool lock() {
#ifdef _WIN32
        DWORD result = WaitForSingleObject(guard, 3);
        if (result == WAIT_ABANDONED) {
            ReleaseMutex(guard);
            disconnect();
        }
        return result == WAIT_OBJECT_0;
#else
        for (int i=0;i<7;++i) {
            if (flock(fd, LOCK_SH | LOCK_NB) == 0) return true;
            usleep(400);
        }
        return false;
#endif
    }
    void unlock() {
#ifdef _WIN32
        ReleaseMutex(guard);
#else
        flock(fd, LOCK_UN);
#endif
    }

public:
    Reader() = default;
    Reader(const Reader &) = delete;
    Reader &operator=(const Reader &) = delete;
    ~Reader() { disconnect(); }
    void set(const std::string &channel) {
        disconnect();
        name.clear();
        if (channel.size()==32 && channel.find_first_not_of("0123456789abcdef")==std::string::npos)
            name = "privacy-" + channel;
    }

    uint64_t serial() const { return last; }
    enum class Result { black, unchanged, frame };
    Result read(uint8_t *dst) {
        if (!view && !connect()) return Result::black;
        if (!lock()) {
            if (last && now()-last_time<=expiry_ms) return Result::unchanged;
            disconnect();
            return Result::black;
        }
        Directory index{};
        std::memcpy(&index, view, sizeof index);
        const auto &h=index.head;
        const auto t=now();
        const auto &head=index.entries[(h.serial-1) % slots];
        bool valid = std::memcmp(h.magic,"PBSAFE02",8)==0 && h.w==width && h.h==height &&
                     h.serial && head.serial==h.serial && head.timestamp==h.timestamp &&
                     h.timestamp<=t && t-h.timestamp<=expiry_ms;
        // A newly opened or overrun reader attaches at the newest sanitized
        // picture. Otherwise consume the next available decision, in order.
        Entry entry=head;
        if (valid && !last && h.serial>=2 && h.serial<=slots+1 &&
            index.entries[1].serial==2 && t-index.entries[1].timestamp<=expiry_ms) {
            entry=index.entries[1];
        } else if (valid && last && last<h.serial && h.serial-last<=slots) {
            const auto &next=index.entries[last % slots];
            if (next.serial==last+1) entry=next;
        }
        valid = valid && entry.timestamp<=h.timestamp && t-entry.timestamp<=expiry_ms;
        bool fresh = valid && (entry.serial!=last || entry.timestamp!=last_time);
        if (fresh) {
            auto offset=sizeof index + (entry.serial-1) % slots * bytes;
            std::memcpy(dst, view + offset, bytes);
        }
        unlock();
        if (!valid) {
            disconnect();
            return Result::black;
        }
        last=entry.serial;
        last_time=entry.timestamp;
        return fresh ? Result::frame : Result::unchanged;
    }
};
} // namespace privacy
