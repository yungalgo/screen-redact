// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#ifndef _WIN32
#error "screen-redact-obs currently targets Windows only"
#endif

#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace screen_redact {
constexpr uint32_t width = 2560, height = 1440;
constexpr size_t bytes = static_cast<size_t>(width) * height * 4;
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
    return GetTickCount64();
}

inline bool is_valid_channel(const std::string &ch) {
    return ch.size() == 32 && ch.find_first_not_of("0123456789abcdef") == std::string::npos;
}

inline std::string read_auto_channel() {
    char buf[MAX_PATH]{};
    DWORD n = GetEnvironmentVariableA("LOCALAPPDATA", buf, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) return {};
    std::ifstream in(std::string(buf, n) + "\\screen-redact\\channel.txt", std::ios::binary);
    if (!in) return {};
    std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    while (!raw.empty() && (raw.back() == '\r' || raw.back() == '\n' || raw.back() == ' ' || raw.back() == '\t'))
        raw.pop_back();
    size_t start = 0;
    while (start < raw.size() && (raw[start] == ' ' || raw[start] == '\t')) ++start;
    std::string ch = raw.substr(start);
    return is_valid_channel(ch) ? ch : std::string{};
}

class Reader {
    const uint8_t *view = nullptr;
    HANDLE mem = nullptr, guard = nullptr;
    std::string name;
    bool auto_mode = true;
    uint64_t last = 0, last_time = 0, last_auto_check = 0;

    bool connect() {
        if (auto_mode) {
            const uint64_t t = now();
            if (name.empty() || t - last_auto_check >= 500) {
                last_auto_check = t;
                const std::string ch = read_auto_channel();
                name = ch.empty() ? std::string{} : ("screen-redact-" + ch);
            }
        }
        if (name.empty()) return false;
        const std::string base = "Local\\" + name;
        guard = OpenMutexA(SYNCHRONIZE | MUTEX_MODIFY_STATE, FALSE, (base + "-guard").c_str());
        if (!guard) return false;
        mem = OpenFileMappingA(FILE_MAP_READ, FALSE, base.c_str());
        if (mem)
            view = static_cast<const uint8_t *>(MapViewOfFile(mem, FILE_MAP_READ, 0, 0, total));
        if (!view) disconnect();
        return view != nullptr;
    }

    void disconnect() {
        if (view) UnmapViewOfFile(view);
        if (mem) CloseHandle(mem);
        if (guard) CloseHandle(guard);
        guard = mem = nullptr;
        view = nullptr;
        last = last_time = 0;
    }

    bool lock() {
        DWORD result = WaitForSingleObject(guard, 3);
        if (result == WAIT_ABANDONED) {
            ReleaseMutex(guard);
            disconnect();
        }
        return result == WAIT_OBJECT_0;
    }

    void unlock() {
        ReleaseMutex(guard);
    }

public:
    Reader() = default;
    Reader(const Reader &) = delete;
    Reader &operator=(const Reader &) = delete;
    ~Reader() { disconnect(); }

    void set(const std::string &channel) {
        disconnect();
        name.clear();
        if (channel.empty()) {
            auto_mode = true;
            last_auto_check = 0;
        } else {
            auto_mode = false;
            if (is_valid_channel(channel))
                name = "screen-redact-" + channel;
        }
    }

    uint64_t serial() const { return last; }
    enum class Result { black, unchanged, frame };

    Result read(uint8_t *dst) {
        if (!view && !connect()) return Result::black;
        if (!lock()) {
            if (last && now() - last_time <= expiry_ms) return Result::unchanged;
            disconnect();
            return Result::black;
        }
        Directory index{};
        std::memcpy(&index, view, sizeof index);
        const auto &h = index.head;
        const auto t = now();
        const auto &head = index.entries[(h.serial - 1) % slots];
        bool valid = std::memcmp(h.magic, "SRSAFE01", 8) == 0 && h.w == width && h.h == height &&
                     h.serial && head.serial == h.serial && head.timestamp == h.timestamp &&
                     h.timestamp <= t && t - h.timestamp <= expiry_ms;

        // Newly opened or overrun readers attach to the newest sanitized picture;
        // otherwise consume the next available decision in sequence order.
        Entry entry = head;
        if (valid && !last && h.serial >= 2 && h.serial <= slots + 1 &&
            index.entries[1].serial == 2 && t - index.entries[1].timestamp <= expiry_ms) {
            entry = index.entries[1];
        } else if (valid && last && last < h.serial && h.serial - last <= slots) {
            const auto &next = index.entries[last % slots];
            if (next.serial == last + 1) entry = next;
        }
        valid = valid && entry.timestamp <= h.timestamp && t - entry.timestamp <= expiry_ms;
        bool fresh = valid && (entry.serial != last || entry.timestamp != last_time);
        if (fresh) {
            auto offset = sizeof index + (entry.serial - 1) % slots * bytes;
            std::memcpy(dst, view + offset, bytes);
        }
        unlock();
        if (!valid) {
            disconnect();
            return Result::black;
        }
        last = entry.serial;
        last_time = entry.timestamp;
        return fresh ? Result::frame : Result::unchanged;
    }
};
} // namespace screen_redact
