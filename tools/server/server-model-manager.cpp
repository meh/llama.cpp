#include "server-model-manager.h"
#include "server-context.h"

#include <algorithm>
#include <chrono>

//
// server_model_manager
//

server_model_manager::server_model_manager(int models_max, bool models_autoload)
    : models_max(models_max), models_autoload(models_autoload) {
}

void server_model_manager::add_model(server_model_info && info) {
    std::lock_guard<std::mutex> lk(mutex);

    if (mapping.find(info.name) != mapping.end()) {
        SRV_WRN("model '%s' already registered, skipping\n", info.name.c_str());
        return;
    }

    std::set<std::string> stripped;
    for (const auto & alias : info.aliases) {
        stripped.insert(string_strip(alias));
    }
    info.aliases = std::move(stripped);

    const std::string name = info.name;
    mapping[name] = std::move(info);
    SRV_INF("registered model '%s'\n", name.c_str());
}

bool server_model_manager::has_model(const std::string & name) const {
    std::lock_guard<std::mutex> lk(mutex);
    return !resolve_model_name(name).empty();
}

std::optional<server_model_info> server_model_manager::get_meta(const std::string & name) const {
    std::lock_guard<std::mutex> lk(mutex);
    auto it = mapping.find(resolve_model_name(name));
    if (it == mapping.end()) {
        return std::nullopt;
    }
    return it->second;
}

std::vector<server_model_info> server_model_manager::get_all_meta() const {
    std::lock_guard<std::mutex> lk(mutex);
    std::vector<server_model_info> result;
    result.reserve(mapping.size());
    for (const auto & [name, info] : mapping) {
        if (!name.empty()) {
            result.push_back(info);
        }
    }
    return result;
}

void server_model_manager::set_model_path(const std::string & name, const std::string & path) {
    std::lock_guard<std::mutex> lk(mutex);
    auto it = mapping.find(name);
    if (it != mapping.end()) {
        it->second.model_path = path;
    }
}

bool server_model_manager::at_capacity() const {
    if (models_max <= 0) {
        return false;
    }

    size_t n_active = 0;
    for (const auto & [name, info] : mapping) {
        if (info.is_running()) {
            n_active++;
        }
    }

    return n_active >= (size_t) models_max;
}

bool server_model_manager::ensure_model_ready(const std::string & name, server_context & ctx, common_params params) {
    return ensure_ready(name, ctx, std::move(params), models_autoload);
}

bool server_model_manager::load(const std::string & name, server_context & ctx, common_params params) {
    // an explicit load is always allowed, autoload only gates the request path
    return ensure_ready(name, ctx, std::move(params), true);
}

bool server_model_manager::ensure_ready(const std::string & name, server_context & ctx, common_params params, bool allow_load) {
    std::unique_lock<std::mutex> lk(mutex);

    const std::string canonical = resolve_model_name(name);
    if (canonical.empty()) {
        SRV_ERR("model '%s' not found\n", name.c_str());
        return false;
    }

    while (true) {
        auto & info = mapping[canonical];

        if (info.status == SERVER_MODEL_STATUS_LOADED) {
            info.last_used = ggml_time_ms();
            return true;
        }

        if (info.status == SERVER_MODEL_STATUS_LOADING) {
            cv.wait(lk, [this, &canonical]() {
                auto it = mapping.find(canonical);
                return it == mapping.end() || it->second.status != SERVER_MODEL_STATUS_LOADING;
            });
            // the model may now be loaded, gone, or failed - re-check from the top
            if (mapping.find(canonical) == mapping.end()) {
                return false;
            }
            if (mapping[canonical].status == SERVER_MODEL_STATUS_LOADING) {
                continue;
            }
            if (mapping[canonical].status == SERVER_MODEL_STATUS_LOADED) {
                mapping[canonical].last_used = ggml_time_ms();
                return true;
            }
            SRV_WRN("model '%s' failed to load, retrying\n", canonical.c_str());
        }

        if (!allow_load) {
            SRV_ERR("model '%s' is not loaded and autoload is disabled\n", canonical.c_str());
            return false;
        }

        if (at_capacity()) {
            const std::string lru = find_lru_model();
            if (lru.empty() || lru == canonical) {
                SRV_ERR("%s", "models_max reached and no model can be evicted\n");
                return false;
            }

            SRV_INF("models_max reached, unloading LRU model '%s'\n", lru.c_str());
            lk.unlock();
            unload(lru, ctx);
            lk.lock();

            // another thread may have taken the freed slot, or loaded this model
            continue;
        }

        return load_locked(lk, canonical, ctx, std::move(params));
    }
}

bool server_model_manager::load_locked(std::unique_lock<std::mutex> & lk, const std::string & name, server_context & ctx, common_params params) {
    {
        auto & info = mapping[name];
        info.status = SERVER_MODEL_STATUS_LOADING;
        info.last_used = ggml_time_ms();

        // the preset is applied here and nowhere else, so repeated options cannot stack up
        if (!info.preset.options.empty()) {
            info.preset.apply_to_params(params);
        }
        params.model.path = info.model_path;
    }

    SRV_INF("loading model '%s' (path: %s)\n", name.c_str(), params.model.path.c_str());

    // the load is slow, so the table must not stay locked while it runs
    lk.unlock();
    bool success;
    {
        std::lock_guard<std::mutex> lk_ctx(mutex_ctx);
        success = ctx.swap_model(params);
    }
    lk.lock();

    auto it = mapping.find(name);
    if (it == mapping.end()) {
        cv.notify_all();
        return false;
    }

    if (success) {
        // ctx holds one model at a time, so the swap dropped whatever was loaded before
        for (auto & [other, other_info] : mapping) {
            if (other != name && other_info.is_running()) {
                other_info.status = SERVER_MODEL_STATUS_UNLOADED;
                other_info.last_used = 0;
            }
        }

        it->second.status = SERVER_MODEL_STATUS_LOADED;
        it->second.exit_code = 0;
        SRV_INF("model '%s' loaded\n", name.c_str());
    } else {
        it->second.status = SERVER_MODEL_STATUS_UNLOADED;
        it->second.exit_code = 1;
        SRV_ERR("model '%s' failed to load\n", name.c_str());
    }

    cv.notify_all();

    return success;
}

void server_model_manager::unload(const std::string & name, server_context & ctx) {
    std::string model_path;

    {
        std::lock_guard<std::mutex> lk(mutex);

        const std::string canonical = resolve_model_name(name);
        if (canonical.empty()) {
            SRV_WRN("model '%s' not found, nothing to unload\n", name.c_str());
            return;
        }

        auto & info = mapping[canonical];
        if (!info.is_running()) {
            SRV_WRN("model '%s' is not running, nothing to unload\n", canonical.c_str());
            return;
        }

        SRV_INF("unloading model '%s'\n", canonical.c_str());
        info.status = SERVER_MODEL_STATUS_UNLOADED;
        info.last_used = 0;
        info.exit_code = 0;

        model_path = info.model_path;
    }

    {
        std::lock_guard<std::mutex> lk_ctx(mutex_ctx);
        // only tear down server_context if it still holds this model, otherwise
        // unloading one model would destroy whatever else was swapped in
        if (ctx.has_model_loaded() && ctx.get_current_model_path() == model_path) {
            ctx.unload_current_model();
        }
    }

    cv.notify_all();
}

void server_model_manager::unload_all(server_context & ctx) {
    unload_all_running(ctx);
}

std::vector<std::string> server_model_manager::unload_all_running(server_context & ctx) {
    std::vector<std::string> unloaded;

    {
        std::lock_guard<std::mutex> lk(mutex);
        for (auto & [name, info] : mapping) {
            if (info.is_running()) {
                SRV_INF("unloading model '%s'\n", name.c_str());
                info.status = SERVER_MODEL_STATUS_UNLOADED;
                info.last_used = 0;
                info.exit_code = 0;
                unloaded.push_back(name);
            }
        }
        last_unloaded = unloaded;
    }

    {
        std::lock_guard<std::mutex> lk_ctx(mutex_ctx);
        if (ctx.has_model_loaded()) {
            ctx.unload_current_model();
        }
    }

    cv.notify_all();

    return unloaded;
}

std::vector<std::string> server_model_manager::take_last_unloaded() {
    std::lock_guard<std::mutex> lk(mutex);
    return std::move(last_unloaded);
}

void server_model_manager::cache(const std::string & name) {
    std::string canonical;
    std::string model_path;

    {
        std::lock_guard<std::mutex> lk(mutex);

        canonical = resolve_model_name(name);
        if (canonical.empty()) {
            SRV_WRN("model '%s' not found, skipping cache\n", name.c_str());
            return;
        }

        auto & info = mapping[canonical];
        if (info.model_path.empty()) {
            SRV_WRN("model '%s' has no model path, skipping cache\n", canonical.c_str());
            return;
        }
        if (info.cached) {
            SRV_INF("model '%s' already cached\n", canonical.c_str());
            return;
        }

        model_path = info.model_path;
    }

    SRV_INF("caching model '%s' (path: %s)\n", canonical.c_str(), model_path.c_str());
    const bool ok = cache_model_file(model_path);

    {
        std::lock_guard<std::mutex> lk(mutex);
        auto it = mapping.find(canonical);
        if (it != mapping.end()) {
            it->second.cached = ok;
        }
    }

    if (ok) {
        SRV_INF("model '%s' cached\n", canonical.c_str());
    } else {
        SRV_WRN("failed to cache model '%s'\n", canonical.c_str());
    }
}

void server_model_manager::cache_all() {
    std::vector<std::string> names;
    {
        std::lock_guard<std::mutex> lk(mutex);
        for (const auto & [name, info] : mapping) {
            if (!name.empty() && !info.model_path.empty() && !info.cached) {
                names.push_back(name);
            }
        }
    }

    for (const auto & name : names) {
        cache(name);
    }
}

std::optional<common_preset> server_model_manager::get_preset(const std::string & name) const {
    std::lock_guard<std::mutex> lk(mutex);
    auto it = mapping.find(resolve_model_name(name));
    if (it == mapping.end()) {
        return std::nullopt;
    }
    return it->second.preset;
}

void server_model_manager::unload_lru(server_context & ctx) {
    std::string lru;
    {
        std::lock_guard<std::mutex> lk(mutex);
        lru = find_lru_model();
    }

    if (!lru.empty()) {
        unload(lru, ctx);
    }
}

std::string server_model_manager::find_lru_model() const {
    std::string lru_name;
    int64_t lru_last_used = INT64_MAX;

    for (const auto & [name, info] : mapping) {
        // a model that is still loading has no meaningful last_used yet
        if (info.status != SERVER_MODEL_STATUS_LOADED) {
            continue;
        }
        if (info.last_used < lru_last_used) {
            lru_name = name;
            lru_last_used = info.last_used;
        }
    }

    return lru_name;
}

std::string server_model_manager::resolve_model_name(const std::string & name) const {
    auto it = mapping.find(name);
    if (it != mapping.end()) {
        return it->first;
    }

    for (const auto & [canonical, info] : mapping) {
        if (info.aliases.count(name) > 0) {
            return canonical;
        }
    }

    return "";
}
