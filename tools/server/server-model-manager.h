#pragma once

#include "common.h"
#include "preset.h"
#include "server-common.h"
#include "server-models.h"

#include <mutex>
#include <condition_variable>
#include <optional>
#include <set>
#include <map>

// in-process model manager for non-router mode multi-model support
//
// unlike router mode (which manages child processes), this manager loads and
// unloads models inside the same process, through server_context
//
//   UNLOADED --> LOADING --> LOADED
//      ^            |
//      +-- failed --+
//
// two locks, never held at the same time:
// - mutex     guards the model table, only for short sections
// - mutex_ctx serialises the slow calls into server_context, so that the table
//             stays readable (GET /models) while a model loads

struct server_model_info {
    std::string name;              // canonical model name
    std::set<std::string> aliases; // aliases that resolve to this model
    std::set<std::string> tags;    // informational tags
    std::string model_path;        // path to the GGUF file
    server_model_status status = SERVER_MODEL_STATUS_UNLOADED;
    int64_t last_used = 0;         // for LRU eviction (milliseconds since epoch)
    int exit_code = 0;             // exit code if failed
    bool cached = false;           // GGUF file is cached in page cache for fast swapping
    common_preset preset;          // per-model preset, applied to common_params at load time

    bool is_ready() const {
        return status == SERVER_MODEL_STATUS_LOADED;
    }

    bool is_running() const {
        return status == SERVER_MODEL_STATUS_LOADED || status == SERVER_MODEL_STATUS_LOADING;
    }

    bool is_failed() const {
        return status == SERVER_MODEL_STATUS_UNLOADED && exit_code != 0;
    }
};

class server_context;

struct server_model_manager {
    server_model_manager(int models_max, bool models_autoload);

    // register a model (from CLI args, presets, etc.)
    void add_model(server_model_info && info);

    // resolves by --id name, --alias, or internal model name
    bool has_model(const std::string & name) const;

    // the result carries the canonical name, for use in later calls
    std::optional<server_model_info> get_meta(const std::string & name) const;

    std::vector<server_model_info> get_all_meta() const;

    void set_model_path(const std::string & name, const std::string & path);

    // load a model, evicting the LRU one if models_max is reached
    bool load(const std::string & name, server_context & ctx, common_params params);

    void unload(const std::string & name, server_context & ctx);

    void unload_all(server_context & ctx);

    // unload every running model and remember the names, so that a later
    // take_last_unloaded() can restore them
    std::vector<std::string> unload_all_running(server_context & ctx);

    // move out the names recorded by unload_all_running()
    std::vector<std::string> take_last_unloaded();

    void unload_lru(server_context & ctx);

    // load the model if needed, evicting the LRU one first
    // refuses to load when --no-models-autoload was given, since this is the
    // on-demand path taken by an incoming request
    // last_used is refreshed here, so a model with no in-flight request is
    // the first candidate for eviction
    bool ensure_model_ready(const std::string & name, server_context & ctx, common_params params);

    // fill the OS page cache for a model file, so swapping to it is fast
    void cache(const std::string & name);

    void cache_all();

    std::optional<common_preset> get_preset(const std::string & name) const;

private:
    // the helpers below need `mutex` held by the caller
    std::string find_lru_model() const;
    std::string resolve_model_name(const std::string & name) const;

    // shared by load() and ensure_model_ready(); allow_load is false when an
    // incoming request asks for a model that autoload is not allowed to bring up
    bool ensure_ready(const std::string & name, server_context & ctx, common_params params, bool allow_load);

    // runs the load; releases `lk` across the server_context call and takes it again before returning
    bool load_locked(std::unique_lock<std::mutex> & lk, const std::string & name, server_context & ctx, common_params params);

    // true when another model already occupies the last slot
    bool at_capacity() const;

    mutable std::mutex mutex;
    std::mutex mutex_ctx;
    std::condition_variable cv;
    std::map<std::string, server_model_info> mapping;
    std::vector<std::string> last_unloaded;
    int models_max;
    bool models_autoload;
};
