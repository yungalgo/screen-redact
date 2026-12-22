// SPDX-License-Identifier: GPL-2.0-or-later
#include "channel.hpp"
#include <obs-module.h>
#include <atomic>
#include <memory>
#include <mutex>

OBS_DECLARE_MODULE()

namespace {
using namespace screen_redact;
struct Input {
    Reader reader;
    std::mutex guard;
    std::vector<uint8_t> pixels = std::vector<uint8_t>(bytes);
    gs_texture_t *texture = nullptr;
    bool dark = true;
    std::atomic<uint64_t> displayed{0};

    void black() {
        std::fill(pixels.begin(), pixels.end(), 0);
        for (size_t i = 3; i < bytes; i += 4) pixels[i] = 255;
    }
    Input() {
        black();
        const uint8_t *src = pixels.data();
        obs_enter_graphics();
        texture = gs_texture_create(width, height, GS_BGRA, 1, &src, GS_DYNAMIC);
        obs_leave_graphics();
    }
    ~Input() {
        obs_enter_graphics();
        gs_texture_destroy(texture);
        obs_leave_graphics();
    }
    void update(obs_data_t *settings) {
        std::lock_guard<std::mutex> lock(guard);
        const char *ch = obs_data_get_string(settings, "channel");
        reader.set(ch ? ch : "");
    }
    void tick() {
        auto state = Reader::Result::black;
        uint64_t serial = 0;
        {
            std::lock_guard<std::mutex> lock(guard);
            state = reader.read(pixels.data());
            serial = reader.serial();
        }
        if (state == Reader::Result::unchanged || (dark && state == Reader::Result::black)) return;
        dark = (state == Reader::Result::black);
        if (dark) black();
        obs_enter_graphics();
        gs_texture_set_image(texture, pixels.data(), width * 4, false);
        displayed.store(dark ? 0 : serial);
        obs_leave_graphics();
    }
    void render() const {
        auto *fx = obs_get_base_effect(OBS_EFFECT_DEFAULT);
        gs_effect_set_texture(gs_effect_get_param_by_name(fx, "image"), texture);
        while (gs_effect_loop(fx, "Draw"))
            gs_draw_sprite(texture, 0, width, height);
    }
};
} // namespace

bool obs_module_load(void) {
    static obs_source_info source{};
    source.id = "screen_redact_input";
    source.type = OBS_SOURCE_TYPE_INPUT;
    source.output_flags = OBS_SOURCE_VIDEO | OBS_SOURCE_CUSTOM_DRAW;
    source.get_name = [](void *) { return "Screen Redact"; };
    source.create = [](obs_data_t *settings, obs_source_t *source) -> void * {
        try {
            auto data = std::make_unique<Input>();
            if (!data->texture) return nullptr;
            data->update(settings);
            // Expose only the presentation counter. No image or OCR data.
            proc_handler_add(
                obs_source_get_proc_handler(source),
                "void screen_redact_state(out int serial)",
                [](void *p, calldata_t *out) {
                    auto n = static_cast<Input *>(p)->displayed.load();
                    calldata_set_int(out, "serial", static_cast<long long>(n));
                },
                data.get());
            return data.release();
        } catch (...) {
            return nullptr;
        }
    };
    source.destroy = [](void *p) { delete static_cast<Input *>(p); };
    source.get_width = [](void *) { return screen_redact::width; };
    source.get_height = [](void *) { return screen_redact::height; };
    source.get_properties = [](void *) {
        auto *p = obs_properties_create();
        obs_properties_add_text(p, "channel", "Local channel ID (leave blank for auto)", OBS_TEXT_PASSWORD);
        return p;
    };
    source.update = [](void *p, obs_data_t *s) { static_cast<Input *>(p)->update(s); };
    source.video_tick = [](void *p, float) { static_cast<Input *>(p)->tick(); };
    source.video_render = [](void *p, gs_effect_t *) { static_cast<Input *>(p)->render(); };
    obs_register_source(&source);
    return true;
}
