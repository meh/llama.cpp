#include "server-connect.h"
#include "server-context.h"
#include "server-http.h"
#include "server-models.h"
#include "server-model-manager.h"
#include "server-cors-proxy.h"
#include "server-stream.h"
#include "server-tools.h"

#include "arg.h"
#include "download.h"
#include "build-info.h"
#include "common.h"
#include "fit.h"
#include "llama.h"
#include "log.h"
#include "preset.h"

// Forward declaration for res_ok (defined in server-models.cpp)
extern void res_ok(std::unique_ptr<server_http_res> & res, const json & response_data);

#include <algorithm>
#include <atomic>
#include <clocale>
#include <exception>
#include <filesystem>
#include <mutex>
#include <signal.h>
#include <thread> // for std::thread::hardware_concurrency
#include <unordered_map>

#if defined(_WIN32)
#include <windows.h>
#endif

static std::function<void(int)> shutdown_handler;
static std::atomic_flag is_terminating = ATOMIC_FLAG_INIT;

#if !defined (_WIN32)
// shutdown_handler locks mutexes, so it cannot run inside a signal handler
// the signal handler wakes up server_signal_handlers, which calls shutdown_handler
// never freed, so a late signal cannot use a destroyed waiter
static server_fd_waiter * signal_waiter = nullptr;
static std::atomic<int> signal_received{0};
#endif

static void signal_handler(int signal) {
    if (is_terminating.test_and_set()) {
        // in case it hangs, we can force terminate the server by hitting Ctrl+C twice
        // this is for better developer experience, we can remove when the server is stable enough
        server_signal_exit("Received second interrupt, terminating immediately.\n");
    }
#if defined (_WIN32)
    // the console handler runs on its own thread, so it can call shutdown_handler directly
    shutdown_handler(signal);
#else
    server_signal_notify(*signal_waiter, signal_received, signal);
#endif
}

// how the server is run; everything is on when it is the llama-server binary
struct server_run_opts {
    bool install_signal_handlers = true; // off when embedded in llama-cli, which handles them itself
    bool resolve_model           = true; // download / resolve -hf and docker models; off when the caller did it already
};

// satisfies -Wmissing-declarations (used by llama command)
int llama_server(int argc, char ** argv);

// to be used via CLI (argc / argv are used by router mode only)
int llama_server(common_params & params, int argc, char ** argv);
void llama_server_terminate();
void llama_server_terminate() {
    if (shutdown_handler) {
        shutdown_handler(0);
    }
}


// wrapper function that handles exceptions and logs errors
// this is to make sure handler_t never throws exceptions; instead, it returns an error response
static server_http_context::handler_t ex_wrapper(server_http_context::handler_t func) {
    return [func = std::move(func)](const server_http_req & req) -> server_http_res_ptr {
        std::string message;
        error_type error;
        try {
            return func(req);
        } catch (const std::invalid_argument & e) {
            // treat invalid_argument as invalid request (400)
            error = ERROR_TYPE_INVALID_REQUEST;
            message = e.what();
        } catch (const common_json_error & e) {
            // JSON parse and type errors are invalid requests (400)
            error = ERROR_TYPE_INVALID_REQUEST;
            message = e.what();
        } catch (const std::exception & e) {
            // treat other exceptions as server error (500)
            error = ERROR_TYPE_SERVER;
            message = e.what();
        } catch (...) {
            error = ERROR_TYPE_SERVER;
            message = "unknown error";
        }

        auto res = std::make_unique<server_http_res>();
        res->status = 500;
        try {
            json error_data = format_error_response(message, error);
            res->status = json_value(error_data, "code", 500);
            res->data = safe_json_to_str({{ "error", error_data }});
            SRV_WRN("got exception: %s\n", res->data.c_str());
        } catch (const std::exception & e) {
            SRV_ERR("got another exception: %s | while handling exception: %s\n", e.what(), message.c_str());
            res->data = "Internal Server Error";
        }
        return res;
    };
}

//
// shared by every role
//

static server_role_type server_role_detect(const common_params & params, server_role & role, bool cli_has_model_presets) {
    if (role.is_managed_by_router()) {
        return role.get_role();
    }
    // a server given no model is a router
    const bool has_model = !params.model.path.empty()
                        || !params.model.url.empty()
                        || !params.model.hf_repo.empty()
                        || !params.model.docker_repo.empty()
                        || cli_has_model_presets;
    return has_model ? SERVER_ROLE_INSTANCE : SERVER_ROLE_ROUTER;
}

// adjust the params for the role; returns false on a configuration error
static bool server_prepare_params(common_params & params, server_role_type role_type) {
    if (role_type != SERVER_ROLE_ROUTER) {
        // validate batch size for embeddings
        // embeddings require all tokens to be processed in a single ubatch
        // see https://github.com/ggml-org/llama.cpp/issues/12836
        if (params.embedding && params.n_batch > params.n_ubatch) {
            SRV_WRN("embeddings enabled with n_batch (%d) > n_ubatch (%d)\n", params.n_batch, params.n_ubatch);
            SRV_WRN("setting n_batch = n_ubatch = %d to avoid assertion failure\n", params.n_ubatch);
            params.n_batch = params.n_ubatch;
        }

        if (params.n_parallel < 0) {
            SRV_TRC("%s", "n_parallel is set to auto, using n_parallel = 4 and kv_unified = true\n");

            params.n_parallel = 4;
            params.kv_unified = true;
        }
    }

    // size the KV pool from --kv-unified-per-slot, unless the user pinned it with -c
    // or with -c 0 for max context
    const bool ctx_pool_auto_sized = params.kv_unified_per_slot > 0 &&
                                     params.n_ctx == 0 &&
                                     (uint32_t) params.fit_params_min_ctx != UINT32_MAX;

    if (ctx_pool_auto_sized) {
        params.n_ctx = params.n_parallel * params.kv_unified_per_slot;
        SRV_INF("--kv-unified-per-slot: sizing KV pool to n_parallel * kv_unified_per_slot = %d * %d = %d\n", params.n_parallel,
                params.kv_unified_per_slot, params.n_ctx);
    }

    // for consistency between server router mode and single-model mode, we set the same model name as alias
    auto model_name = params.model.get_name();
    if (params.model_alias.empty() && !model_name.empty()) {
        params.model_alias.insert(model_name);
    }

    // check early, so a missing llama-connect fails-fast
    if (params.server_connect) {
        const std::string reason = server_connect::unavailable_reason(params);
        if (!reason.empty()) {
            SRV_ERR("--connect is not available: %s\n", reason.c_str());
            return false;
        }
        params.server_connect_code = server_connect::resolve_code(params.server_connect_code);
    } else if (!params.server_connect_code.empty()) {
        // the code is only meaningful while the tunnel runs, and /props keys off it being set
        SRV_WRN("%s", "--connect-code is ignored without --connect\n");
        params.server_connect_code.clear();
    }

    return true;
}

// the API of every server; a router points the handlers in routes at its proxies before calling this
static void server_register_routes(server_http_context & ctx_http, server_routes & routes) {
    ctx_http.get ("/health",                   ex_wrapper(routes.get_health)); // public endpoint (no API key check)
    ctx_http.get ("/v1/health",                ex_wrapper(routes.get_health)); // public endpoint (no API key check)
    ctx_http.get ("/metrics",                  ex_wrapper(routes.get_metrics));
    ctx_http.get ("/props",                    ex_wrapper(routes.get_props));
    ctx_http.post("/props",                    ex_wrapper(routes.post_props));
    ctx_http.get ("/models",                   ex_wrapper(routes.get_models));
    ctx_http.get ("/v1/models",                ex_wrapper(routes.get_models));
    ctx_http.post("/completion",               ex_wrapper(routes.post_completions)); // legacy
    ctx_http.post("/completions",              ex_wrapper(routes.post_completions));
    ctx_http.post("/v1/completions",           ex_wrapper(routes.post_completions_oai));
    ctx_http.post("/chat/completions",         ex_wrapper(routes.post_chat_completions));
    ctx_http.post("/v1/chat/completions",      ex_wrapper(routes.post_chat_completions));
    ctx_http.post("/v1/chat/completions/control", ex_wrapper(routes.post_control));
    ctx_http.post("/v1/responses",             ex_wrapper(routes.post_responses_oai));
    ctx_http.post("/responses",                ex_wrapper(routes.post_responses_oai));
    ctx_http.post("/v1/audio/transcriptions",  ex_wrapper(routes.post_transcriptions_oai));
    ctx_http.post("/audio/transcriptions",     ex_wrapper(routes.post_transcriptions_oai));
    ctx_http.post("/tts",                      ex_wrapper(routes.post_tts));
    ctx_http.post("/v1/audio/speech",          ex_wrapper(routes.post_speech_oai));
    ctx_http.post("/audio/speech",             ex_wrapper(routes.post_speech_oai));
    ctx_http.ws  ("/v1/realtime",              routes.ws_realtime);
    ctx_http.post("/v1/messages",              ex_wrapper(routes.post_anthropic_messages)); // anthropic messages API
    ctx_http.post("/infill",                   ex_wrapper(routes.post_infill));
    ctx_http.post("/embedding",                ex_wrapper(routes.post_embeddings)); // legacy
    ctx_http.post("/embeddings",               ex_wrapper(routes.post_embeddings));
    ctx_http.post("/v1/embeddings",            ex_wrapper(routes.post_embeddings_oai));
    ctx_http.post("/rerank",                   ex_wrapper(routes.post_rerank));
    ctx_http.post("/reranking",                ex_wrapper(routes.post_rerank));
    ctx_http.post("/v1/rerank",                ex_wrapper(routes.post_rerank));
    ctx_http.post("/v1/reranking",             ex_wrapper(routes.post_rerank));
    ctx_http.post("/v1/systemone",             ex_wrapper(routes.post_systemone));
    ctx_http.post("/tokenize",                 ex_wrapper(routes.post_tokenize));
    ctx_http.post("/detokenize",               ex_wrapper(routes.post_detokenize));
    ctx_http.post("/apply-template",           ex_wrapper(routes.post_apply_template));
    // token counting
    ctx_http.post("/chat/completions/input_tokens",    ex_wrapper(routes.post_chat_completions_tok));
    ctx_http.post("/v1/chat/completions/input_tokens", ex_wrapper(routes.post_chat_completions_tok));
    ctx_http.post("/responses/input_tokens",           ex_wrapper(routes.post_responses_tok_oai));
    ctx_http.post("/v1/responses/input_tokens",        ex_wrapper(routes.post_responses_tok_oai));
    ctx_http.post("/v1/messages/count_tokens",         ex_wrapper(routes.post_anthropic_count_tokens)); // anthropic token counting
    // LoRA adapters hotswap
    ctx_http.get ("/lora-adapters",            ex_wrapper(routes.get_lora_adapters));
    ctx_http.post("/lora-adapters",            ex_wrapper(routes.post_lora_adapters));
    // Save & load slots
    ctx_http.get ("/slots",                    ex_wrapper(routes.get_slots));
    ctx_http.post("/slots/:id_slot",           ex_wrapper(routes.post_slots));

    // Google Cloud Platform (Vertex AI) compat
    ctx_http.register_gcp_compat();
}

// resumable streaming, see server-stream.h: an instance binds the local session factories,
// a router binds proxies that resolve the owning child
static void server_register_stream_routes(
        server_http_context & ctx_http,
        const server_http_context::handler_t & stream_get,
        const server_http_context::handler_t & streams_lookup,
        const server_http_context::handler_t & stream_delete) {
    ctx_http.get ("/v1/stream",                ex_wrapper(stream_get));
    ctx_http.post("/v1/streams/lookup",        ex_wrapper(streams_lookup));
    ctx_http.del ("/v1/stream",                ex_wrapper(stream_delete));
}

// the features behind a flag, and the warning about the ones that must not face untrusted clients
// returns false when one of them fails to start
static bool server_setup_features(
        server_http_context & ctx_http,
        const common_params & params,
        server_mcp & mcp_mgr,
        server_tools & tools,
        server_role_type role_type) {
    // return 403 for disabled features
    server_http_context::handler_t res_403 = [](const server_http_req &) {
        auto res = std::make_unique<server_http_res>();
        res->status = 403;
        res->data = safe_json_to_str({
            {"error", {
                {"message", "this feature is disabled"},
                {"type", "feature_disabled"},
            }}
        });
        return res;
    };

    if (params.cors_origins == "*" && params.api_keys.empty()) {
        SRV_WRN("%s", "security: no API key is set and CORS allows all origins (see https://github.com/ggml-org/llama.cpp/pull/25655)\n");
    }

    // tools can run shell commands: do not expose them to the network without auth
    const bool tools_enabled = !params.server_tools.empty() || !params.mcp_servers_config.empty() || !params.mcp_servers_json.empty() || params.ui_mcp_proxy;
    const bool loopback_only = std::all_of(params.hostnames.begin(), params.hostnames.end(), [](const std::string & h) {
        return string_ends_with(h, ".sock") || h == "localhost" || h == "::1" || h == "[::1]" || string_starts_with(h, "127.");
    });
    if (tools_enabled && !loopback_only && params.api_keys.empty() && !params.server_tools_allow_unauth) {
        SRV_ERR("%s", "security: server tools, MCP servers or MCP proxy are enabled on a non-loopback address without an API key\n");
        SRV_ERR("%s", "set --api-key, bind to 127.0.0.1, or pass --allow-unauthenticated-tools on a trusted network\n");
        return false;
    }

    std::vector<std::string> warn_names;
    if (role_type == SERVER_ROLE_ROUTER) {
        warn_names.push_back("router mode");
    }

    if (params.server_connect) {
        warn_names.push_back("peer-to-peer tunnel (llama-connect, experimental)");
    }

    // CORS proxy (EXPERIMENTAL, only used by Llama Chat for MCP)
    if (params.ui_mcp_proxy) {
        ctx_http.get ("/cors-proxy",      ex_wrapper(proxy_make_handler("GET",  params.ui_mcp_proxy_allow_private_urls)));
        ctx_http.post("/cors-proxy",      ex_wrapper(proxy_make_handler("POST", params.ui_mcp_proxy_allow_private_urls)));
        warn_names.push_back(params.ui_mcp_proxy_allow_private_urls
            ? "MCP proxy (experimental, local and private addresses allowed)"
            : "MCP proxy (experimental)");
    } else {
        ctx_http.get ("/cors-proxy",      ex_wrapper(res_403));
        ctx_http.post("/cors-proxy",      ex_wrapper(res_403));
    }

    try {
        mcp_mgr.start(params);
    } catch (const std::exception & e) {
        SRV_ERR("MCP starting failed: %s\n", e.what());
        return false;
    }

    if (!params.server_tools.empty() || !mcp_mgr.empty()) {
        try {
            tools.setup(params.server_tools, mcp_mgr, params.server_tools_runtime);
        } catch (const std::exception & e) {
            SRV_ERR("tools setup failed: %s\n", e.what());
            return false;
        }
        ctx_http.get ("/tools",           ex_wrapper(tools.handle_get));
        ctx_http.post("/tools",           ex_wrapper(tools.handle_post));
        ctx_http.get ("/tools/tasks/events", ex_wrapper(tools.handle_tasks_events));
        ctx_http.get ("/tools/tasks/output", ex_wrapper(tools.handle_tasks_output));
        ctx_http.post("/tools/tasks",        ex_wrapper(tools.handle_tasks_create));
        ctx_http.del ("/tools/tasks",        ex_wrapper(tools.handle_tasks_stop));
        if (!params.server_tools.empty()) {
            warn_names.push_back("server tools (experimental)");
        }
        if (!params.server_tools_runtime.empty()) {
            warn_names.push_back("tools runtime (experimental)");
        }
        if (!mcp_mgr.empty()) {
            warn_names.push_back("MCP servers (experimental)");
        }
    } else {
        ctx_http.get ("/tools",           ex_wrapper(res_403));
        ctx_http.post("/tools",           ex_wrapper(res_403));
        ctx_http.get ("/tools/tasks/events", ex_wrapper(res_403));
        ctx_http.get ("/tools/tasks/output", ex_wrapper(res_403));
        ctx_http.post("/tools/tasks",        ex_wrapper(res_403));
        ctx_http.del ("/tools/tasks",        ex_wrapper(res_403));
    }

    if (!warn_names.empty()) {
        std::string features;
        for (const auto & name : warn_names) {
            if (!features.empty()) features += ", ";
            features += name;
        }
        SRV_WRN("security: %s enabled - do not expose to untrusted environments\n", features.c_str());
    }

    return true;
}

// must be declared after the variables used by shutdown_handler, so the thread is joined before they are destroyed
struct server_signal_handlers {
    std::thread th;
    std::atomic<bool> stopping{false};

    void install() {
#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__))
        if (signal_waiter == nullptr) {
            signal_waiter = new server_fd_waiter();
        }
        th = std::thread([this]() {
            std::vector<bool> ready;
            while (!stopping.load()) {
                signal_waiter->wait({}, ready, -1);
                const int signal = signal_received.exchange(0);
                if (signal != 0) {
                    shutdown_handler(signal);
                }
            }
        });
        struct sigaction sigint_action;
        sigint_action.sa_handler = signal_handler;
        sigemptyset (&sigint_action.sa_mask);
        sigint_action.sa_flags = 0;
        sigaction(SIGINT, &sigint_action, NULL);
        sigaction(SIGTERM, &sigint_action, NULL);
#elif defined (_WIN32)
        auto console_ctrl_handler = +[](DWORD ctrl_type) -> BOOL {
            return (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT) ? (signal_handler(SIGINT), true) : false;
        };
        SetConsoleCtrlHandler(reinterpret_cast<PHANDLER_ROUTINE>(console_ctrl_handler), true);
#endif
    }

    ~server_signal_handlers() {
#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__))
        if (th.joinable()) {
            stopping.store(true);
            signal_waiter->wake();
            th.join();
        }
#endif
    }
};

// once the HTTP server listens: log the addresses and spawn llama-connect if asked, so the port is
// bound and the child startup health check reaches us. the destructor of connect_proc stops it
static bool server_on_listening(server_http_context & ctx_http, const common_params & params, server_connect & connect_proc) {
    for (const auto & address : ctx_http.listening_addresses) {
        SRV_INF("listening on %s\n", address.c_str());
    }

    if (params.server_connect && !connect_proc.start(params, ctx_http.port)) {
        SRV_ERR("%s", "exiting due to llama-connect error\n");
        return false;
    }
    return true;
}

// throttled download progress, shared by the download worker and single-model mode
struct server_download_progress : public common_download_callback {
    // called under the lock, the files are downloaded in parallel threads
    std::function<void(const common_download_progress &)> on_progress;
    std::function<bool()> should_stop;
    // throttle each file on its own, a shared timer lets a small, fast file (e.g. a draft) starve the updates of the others
    std::mutex mutex;
    std::unordered_map<std::string, int64_t> last_progress_time;

    void notify(const common_download_progress & p) {
        std::lock_guard<std::mutex> lk(mutex);
        on_progress(p);
    }
    void on_start(const common_download_progress & p) override {
        notify(p);
    }
    void on_update(const common_download_progress & p) override {
        int64_t now = ggml_time_ms();
        // the first update of a file always passes, it carries the file's total size
        std::lock_guard<std::mutex> lk(mutex);
        auto it = last_progress_time.find(p.url);
        if (it != last_progress_time.end() && now - it->second < 100) {
            return;
        }
        last_progress_time[p.url] = now;
        on_progress(p);
    }
    void on_done(const common_download_progress & p, bool) override {
        notify(p);
    }
    bool is_cancelled() const override {
        return should_stop ? should_stop() : false;
    }
};

//
// download worker: a child of the router that pulls a model into the cache and reports the progress
//

static int server_run_download(common_params & params, server_role & role) {
    auto cancelled = std::make_shared<std::atomic<bool>>(false);

    // monitor stdin for cancellation command from the router
    std::thread signal_thread = role.setup([cancelled](int) {
        cancelled->store(true, std::memory_order_relaxed);
    });

    server_download_progress dl;
    dl.on_progress = [&role](const common_download_progress & p) {
        role.notify_to_router(server_state_to_str(SERVER_STATE_DOWNLOADING), {
            {"url", p.url},
            {"downloaded", p.downloaded},
            {"total", p.total},
        });
    };
    dl.should_stop = [cancelled]() {
        return cancelled->load(std::memory_order_relaxed);
    };

    bool ok = true;
    try {
        common_models_handler handler = common_models_handler_init(params, LLAMA_EXAMPLE_SERVER);
        common_models_handler_apply(handler, params, &dl);
    } catch (const std::exception & e) {
        auto model_name = params.model.get_name();
        SRV_ERR("download failed for model name=%s: %s\n", model_name.c_str(), e.what());
        ok = false;
    }

    role.notify_to_router(server_state_to_str(SERVER_STATE_DOWNLOADING), {
        {"result", ok ? "download_finished" : "download_failed"},
    });

    // router should send CMD_ROUTER_TO_CHILD_EXIT after receiving the result
    if (signal_thread.joinable()) {
        signal_thread.join();
    }

    SRV_INF("download completed %s\n", ok ? "successfully" : "with errors");
    return 0;
}

//
// measure worker: a child of the router, reports the memory a model needs without loading it
//

static int server_run_measure(common_params & params, server_role & role, common_models_handler & models_handler) {
    // the router sets --offline: only resolve the local path, never download
    try {
        common_models_handler_apply(models_handler, params);
    } catch (const std::exception & e) {
        SRV_ERR("failed to resolve model: %s\n", e.what());
        return 1;
    }

    const std::string model_name = params.model.get_name();

    // TODO: mmproj is not in llama_get_memory_breakdown, a multimodal model is underestimated
    json payload;
    try {
        common_memory_reports m = common_measure_memory(params);
        payload = {
            {"result",      "measured"},
            {"n_ctx_train", m.n_ctx_train},
            {"min",         server_model_memory(m.n_ctx_min, m.info_min).to_json()},
            {"max",         server_model_memory(m.n_ctx_max, m.info_max).to_json()},
        };
        SRV_INF("memory measured for model name=%s at n_ctx=%u (min) and n_ctx=%u (max)\n",
            model_name.c_str(), m.n_ctx_min, m.n_ctx_max);
    } catch (const std::exception & e) {
        SRV_ERR("failed to measure memory for model name=%s: %s\n", model_name.c_str(), e.what());
        payload = {
            {"result", "failed"},
            {"error",  e.what()},
        };
    }

    role.notify_to_router(server_state_to_str(SERVER_STATE_MEASURING), payload);
    return 0;
}

// resolve a HF repo from a per-model preset to a local GGUF path, downloading it if needed
static std::string resolve_hf_model_path(const common_params & params, const std::string & hf_repo, const std::string & hf_file) {
    common_params tmp;
    tmp.hf_token      = params.hf_token;
    tmp.offline       = params.offline;
    tmp.model.hf_repo = hf_repo;
    tmp.model.hf_file = hf_file;

    common_models_handler handler = common_models_handler_init(tmp, LLAMA_EXAMPLE_SERVER);
    common_models_handler_apply(handler, tmp);

    return tmp.model.path;
}

//
// router
//

static int server_run_router(common_params & params, int argc, char ** argv, const server_run_opts & opts) {
    SRV_INF("%s", "starting server in router mode. models will be automatically loaded on-demand\n");

    // note: this is guaranteed to out-live ctx_http and tools
    server_mcp mcp_mgr;

    // the router loads no model, its context stays empty; the routes it does not proxy still need one
    server_context ctx_server;
    server_routes  routes(params, ctx_server);
    server_tools   tools;

    server_http_context ctx_http;
    if (!ctx_http.init(params)) {
        SRV_ERR("%s", "failed to initialize HTTP server\n");
        return 1;
    }

    // setup server instances manager
    std::optional<server_models_routes> models_routes;
    try {
        models_routes.emplace(params, argc, argv);
    } catch (const std::exception & e) {
        SRV_ERR("failed to initialize router models: %s\n", e.what());
        return 1;
    }

    // proxy handlers
    // note: routes.get_health stays the same
    routes.get_metrics                 = models_routes->proxy_get;
    routes.post_props                  = models_routes->proxy_post;
    routes.post_completions            = models_routes->proxy_post;
    routes.post_completions_oai        = models_routes->proxy_post;
    routes.post_chat_completions       = models_routes->proxy_post;
    routes.post_control                = models_routes->proxy_post;
    routes.post_responses_oai          = models_routes->proxy_post;
    routes.post_transcriptions_oai     = models_routes->proxy_post;
    routes.post_tts                    = models_routes->proxy_post;
    routes.post_speech_oai             = models_routes->proxy_post;
    routes.ws_realtime                 = models_routes->proxy_ws;
    routes.post_anthropic_messages     = models_routes->proxy_post;
    routes.post_anthropic_count_tokens = models_routes->proxy_post;
    routes.post_infill                 = models_routes->proxy_post;
    routes.post_embeddings             = models_routes->proxy_post;
    routes.post_embeddings_oai         = models_routes->proxy_post;
    routes.post_rerank                 = models_routes->proxy_post;
    routes.post_systemone              = models_routes->proxy_post;
    routes.post_tokenize               = models_routes->proxy_post;
    routes.post_detokenize             = models_routes->proxy_post;
    routes.post_apply_template         = models_routes->proxy_post;
    routes.post_chat_completions_tok   = models_routes->proxy_post;
    routes.post_responses_tok_oai      = models_routes->proxy_post;
    routes.get_lora_adapters           = models_routes->proxy_get;
    routes.post_lora_adapters          = models_routes->proxy_post;
    routes.get_slots                   = models_routes->proxy_get;
    routes.post_slots                  = models_routes->proxy_post;

    // custom routes for router
    routes.get_props                   = models_routes->get_router_props;
    routes.get_models                  = models_routes->get_router_models;

    ctx_http.post("/models",               ex_wrapper(models_routes->post_router_models));
    ctx_http.post("/models/load",          ex_wrapper(models_routes->post_router_models_load));
    ctx_http.post("/models/unload",        ex_wrapper(models_routes->post_router_models_unload));
    ctx_http.post("/models/cache",         ex_wrapper(models_routes->post_router_models_cache));
    ctx_http.get ("/models/sse",           ex_wrapper(models_routes->get_router_models_sse));
    ctx_http.del ("/models",               ex_wrapper(models_routes->del_router_models));

    server_register_routes(ctx_http, routes);
    server_register_stream_routes(ctx_http,
        models_routes->router_stream_get,
        models_routes->router_streams_lookup,
        models_routes->router_stream_delete);

    if (!server_setup_features(ctx_http, params, mcp_mgr, tools, SERVER_ROLE_ROUTER)) {
        return 1;
    }

    auto clean_up = [&models_routes, &mcp_mgr]() {
        SRV_INF("%s: cleaning up before exit...\n", __func__);
        // stop the session GC first, it finalizes live sessions and wakes pending readers
        server_stream_session_manager_stop();
        if (models_routes.has_value()) {
            models_routes->stopping.store(true); // maybe redundant, but just to be safe
            models_routes->models.unload_all();
        }
        mcp_mgr.shutdown();
        llama_backend_free();
    };

    if (!ctx_http.start()) {
        clean_up();
        SRV_ERR("%s", "exiting due to HTTP server error\n");
        return 1;
    }
    ctx_http.is_ready.store(true);

    shutdown_handler = [&](int) {
        if (models_routes.has_value()) {
            // important to disconnect any SSE clients
            models_routes->stopping.store(true);
        }
        mcp_mgr.shutdown();
        ctx_http.stop();
    };

    try {
        models_routes->models.load_startup_models();
    } catch (const std::exception & e) {
        SRV_ERR("failed to load models on startup: %s\n", e.what());
        ctx_http.stop();
        ctx_http.join();
        clean_up();
        return 1;
    }

    server_signal_handlers sig_handlers;
    if (opts.install_signal_handlers) {
        sig_handlers.install();
    }

    server_connect connect_proc;
    if (!server_on_listening(ctx_http, params, connect_proc)) {
        ctx_http.stop();
        ctx_http.join();
        clean_up();
        return 1;
    }

    if (!params.models_preset_hf.empty()) {
        SRV_WRN(      "NOTE: using preset.ini from HF repo '%s'\n", params.models_preset_hf.c_str());
        SRV_WRN("%s", "      please only use presets that you can trust! Unknown presets may be unsafe\n");
    }

    ctx_http.join(); // keep the main thread alive

    // when the HTTP server stops, clean up and exit
    clean_up();

    return 0;
}

//
// instance
//

static int server_run_instance(common_params & params, server_role & role, common_models_handler & models_handler, const common_preset_load_result & cli_load_result, const server_run_opts & opts) {
    // a router child reports its state to the router, a single-model server to its own /models/sse clients
    const bool managed = role.is_managed_by_router();
    const std::string model_name = server_get_model_name(params);
    server_models_sse sse(/* replay_last */ true);
    std::atomic<bool> sse_stopping = false;

    auto notify = [&](const std::string & event, const json & data = nullptr) {
        if (!managed) {
            sse.notify(event, model_name, data);
        }
    };
    auto notify_status = [&](server_model_status status, json data = json::object()) {
        data["status"] = server_model_status_to_string(status);
        notify("status_change", data);
    };

    // note: this is guaranteed to out-live ctx_http and tools
    server_mcp mcp_mgr;

    // struct that contains llama context and inference
    server_context ctx_server;
    server_routes  routes(params, ctx_server);
    server_tools   tools;

    // Multi-model manager for non-router mode
    std::unique_ptr<server_model_manager> model_manager;
    std::string model_manager_base_model_name;

    const bool cli_has_model_presets = !cli_load_result.model_presets.empty();

    server_http_context ctx_http;
    if (!ctx_http.init(params)) {
        SRV_ERR("%s", "failed to initialize HTTP server\n");
        return 1;
    }

    server_register_routes(ctx_http, routes);
    server_register_stream_routes(ctx_http,
        server_stream_make_get_handler(),
        server_stream_make_lookup_handler(),
        server_stream_make_delete_handler());
    if (!managed) {
        ctx_http.get("/models/sse", ex_wrapper(sse.make_handler([&sse_stopping]() {
            return sse_stopping.load(std::memory_order_relaxed);
        })));
    }

    if (!server_setup_features(ctx_http, params, mcp_mgr, tools, SERVER_ROLE_INSTANCE)) {
        return 1;
    }

    // Check if multi-model support is enabled
    // Also check if -- separator was used with multiple models
    bool multi_model_enabled = params.models_max > 1 || !params.models_preset.empty() || !params.models_dir.empty() || cli_has_model_presets;

    if (multi_model_enabled) {
        LOG_INF("%s: starting multi-model server (models_max=%d)\n", __func__, params.models_max);
    } else {
        LOG_INF("%s: starting single-model server\n", __func__);
    }

    // setup clean up function, to be called before exit
    auto clean_up = [&ctx_http, &ctx_server, &mcp_mgr, &sse_stopping, &model_manager]() {
        SRV_INF("%s: cleaning up before exit...\n", __func__);
        // stop the session GC first, it finalizes live sessions and wakes pending readers
        server_stream_session_manager_stop();
        sse_stopping.store(true); // disconnect the SSE clients
        ctx_http.stop();
        ctx_server.terminate();
        mcp_mgr.shutdown();
        if (model_manager) {
            model_manager->unload_all(ctx_server);
        }
        llama_backend_free();
    };

    // start the HTTP server before downloading and loading the model to be able to serve /health and /models/sse requests
    if (!ctx_http.start()) {
        clean_up();
        SRV_ERR("%s", "exiting due to HTTP server error\n");
        return 1;
    }

    // -hf / docker: download if needed and resolve the local path. a child resolves what the router downloaded
    if (opts.resolve_model) {
        json progress = json::object(); // url -> {done, total}, the same shape as the router sends
        server_download_progress dl;
        dl.on_progress = [&](const common_download_progress & p) {
            if (p.total == 0) {
                return; // not started yet, or found in the cache
            }
            progress[p.url] = {
                {"done",  p.downloaded},
                {"total", p.total},
            };
            notify("download_progress", {{"progress", progress}});
        };
        try {
            common_models_handler_apply(models_handler, params, managed ? nullptr : &dl);
            if (!progress.empty()) {
                notify("download_finished");
            }
        } catch (const std::exception & e) {
            SRV_ERR("failed to download model: %s\n", e.what());
            notify("download_failed");
            notify_status(SERVER_MODEL_STATUS_UNLOADED, {{"exit_code", 1}});
            clean_up();
            ctx_http.join();
            return 1;
        }
    }

    // If CLI had -- separated model presets, the first one is the base model
    // Use its path and override params so ctx_server.load_model loads the right model
    std::string cli_base_model_path;
    std::string cli_base_model_name;
    if (cli_has_model_presets && !cli_load_result.model_presets.empty()) {
        const auto & first_preset = cli_load_result.model_presets[0];
        first_preset.get_option("LLAMA_ARG_MODEL", cli_base_model_path);
        if (cli_base_model_path.empty()) {
            first_preset.get_option("-m", cli_base_model_path);
        }
        if (cli_base_model_path.empty()) {
            first_preset.get_option("LLAMA_ARG_HF_REPO", cli_base_model_path);
        }
        if (cli_base_model_path.empty()) {
            first_preset.get_option("LLAMA_ARG_HF_FILE", cli_base_model_path);
        }
        // Resolve HF repo to local path for the base model (first preset)
        // This must happen before common_params_parse_ex processes subsequent presets
        // which would overwrite params.model.hf_repo
        std::string hf_repo_check;
        bool has_hf_repo = first_preset.get_option("LLAMA_ARG_HF_REPO", hf_repo_check);
        LOG_INF("%s: first preset: cli_base_model_path='%s' has_hf_repo=%d\n", __func__, cli_base_model_path.c_str(), has_hf_repo);
        if (!cli_base_model_path.empty() && has_hf_repo) {
            std::string hf_repo;
            first_preset.get_option("LLAMA_ARG_HF_REPO", hf_repo);
            // hf_file may be empty, the handler then picks the best match for the repo quant tag
            std::string hf_file;
            first_preset.get_option("LLAMA_ARG_HF_FILE", hf_file);
            std::string resolved = resolve_hf_model_path(params, hf_repo, hf_file);
            if (!resolved.empty()) {
                cli_base_model_path = resolved;
                LOG_INF("%s: resolved HF repo '%s' to local path '%s'\n", __func__, hf_repo.c_str(), cli_base_model_path.c_str());
            }
        }
        if (!cli_base_model_path.empty()) {
            params.model.path = cli_base_model_path;
            cli_base_model_name = std::filesystem::path(cli_base_model_path).filename().string();
            LOG_INF("%s: using CLI -- separated model as base: %s\n", __func__, cli_base_model_path.c_str());
        }
        // Extract --id from the first model preset (index 0 in model_presets = first block after --)
        // params.model_id is overwritten by subsequent --id flags during common_params_parse
        std::string cli_base_model_id;
        if (!cli_load_result.model_presets.empty()) {
            cli_load_result.model_presets[0].get_option("LLAMA_ARG_ID", cli_base_model_id);
        }
        if (!cli_base_model_id.empty()) {
            params.model_id = cli_base_model_id;
            LOG_INF("%s: base model id from first model preset: %s\n", __func__, cli_base_model_id.c_str());
        }
    }

    // Determine base model name
    for (const auto & alias : params.model_alias) {
        if (!alias.empty()) {
            model_manager_base_model_name = alias;
            break;
        }
    }
    if (model_manager_base_model_name.empty() && cli_base_model_name.empty()) {
        if (!params.model.get_name().empty()) {
            model_manager_base_model_name = params.model.get_name();
        }
    }
    if (model_manager_base_model_name.empty() && !cli_base_model_name.empty()) {
        model_manager_base_model_name = cli_base_model_name;
    }
    // --id overrides the model name
    if (!params.model_id.empty()) {
        model_manager_base_model_name = params.model_id;
    }
    if (model_manager_base_model_name.empty()) {
        // fallback: derive model name from file name
        auto model_path = std::filesystem::path(params.model.path);
        model_manager_base_model_name = model_path.filename().string();
    }

    // For CLI -- separated models, create model manager before loading
    // so that additional models can be registered alongside the base model
    if (cli_has_model_presets) {
        model_manager = std::make_unique<server_model_manager>(params.models_max, params.models_autoload);

        // Register the base model
        server_model_info base_info;
        base_info.name = model_manager_base_model_name;
        base_info.model_path = params.model.path;
        base_info.aliases = params.model_alias;
        base_info.tags = params.model_tags;
        base_info.status = SERVER_MODEL_STATUS_LOADED;
        base_info.last_used = ggml_time_ms();
        // Args after the first -- are this model's per-model preset; args before -- are
        // global defaults already in `params`, so on reload we re-apply only this preset.
        base_info.preset = cli_load_result.model_presets.empty()
            ? cli_load_result.base_preset
            : cli_load_result.model_presets[0];
        if (!base_info.name.empty()) {
            model_manager->add_model(std::move(base_info));
        }

        // Register additional models from CLI -- separated model presets
        for (size_t i = 1; i < cli_load_result.model_presets.size(); i++) {
            const auto & mp = cli_load_result.model_presets[i];
            std::string model_path;
            mp.get_option("LLAMA_ARG_MODEL", model_path);
            if (model_path.empty()) {
                mp.get_option("-m", model_path);
            }
            if (model_path.empty()) {
                mp.get_option("LLAMA_ARG_HF_REPO", model_path);
            }
            if (!model_path.empty()) {
                std::string preset_name = std::filesystem::path(model_path).filename().string();
                // Check if --id was specified for this preset
                std::string id_str;
                mp.get_option("LLAMA_ARG_ID", id_str);
                if (!id_str.empty()) {
                    preset_name = id_str;
                }
                server_model_info info;
                info.name = preset_name;
                info.model_path = model_path;
                info.status = SERVER_MODEL_STATUS_UNLOADED;
                info.last_used = 0;

                // Parse --alias and --tags from preset
                std::string alias_str;
                if (mp.get_option("LLAMA_ARG_ALIAS", alias_str)) {
                    std::stringstream ss(alias_str);
                    std::string token;
                    while (std::getline(ss, token, ',')) {
                        token = string_strip(token);
                        if (!token.empty()) {
                            info.aliases.insert(token);
                        }
                    }
                }
                std::string tag_str;
                if (mp.get_option("LLAMA_ARG_TAGS", tag_str)) {
                    std::stringstream ss(tag_str);
                    std::string token;
                    while (std::getline(ss, token, ',')) {
                        token = string_strip(token);
                        if (!token.empty()) {
                            info.tags.insert(token);
                        }
                    }
                }

                info.preset = mp;
                SRV_INF("registering model '%s' (status=%d)\n", info.name.c_str(), (int)info.status);
                model_manager->add_model(std::move(info));
            }
        }
    }

    // Wire up model_manager pointer to routes (CLI case)
    if (cli_has_model_presets) {
        routes.set_model_manager(model_manager.get());
    }

    // Resolve HF repo to local path for additional CLI models (base model already resolved above)
    // Also update each model's path in the model manager
    if (cli_has_model_presets) {
        for (size_t i = 1; i < cli_load_result.model_presets.size(); i++) {
            const auto & mp = cli_load_result.model_presets[i];
            std::string hf_repo;
            if (mp.get_option("LLAMA_ARG_HF_REPO", hf_repo) && !hf_repo.empty()) {
                std::string hf_file;
                mp.get_option("LLAMA_ARG_HF_FILE", hf_file);
                std::string resolved = resolve_hf_model_path(params, hf_repo, hf_file);
                if (!resolved.empty()) {
                    // Find the model name for this preset
                    std::string id_str;
                    mp.get_option("LLAMA_ARG_ID", id_str);
                    std::string model_path;
                    mp.get_option("LLAMA_ARG_MODEL", model_path);
                    if (model_path.empty()) {
                        model_path = hf_repo;
                    }
                    std::string preset_name = id_str.empty() ? std::filesystem::path(model_path).filename().string() : id_str;
                    model_manager->set_model_path(preset_name, resolved);
                    SRV_INF("%s: resolved model '%s' HF repo '%s' to '%s'\n", __func__, preset_name.c_str(), hf_repo.c_str(), resolved.c_str());
                }
            }
        }
    }

    // Restore base model path for loading (additional model resolution overwrote it)
    if (cli_has_model_presets && !cli_base_model_path.empty()) {
        params.model.path = cli_base_model_path;
    }

    // Build the first model's load params: global defaults (`params`, args before --)
    // overlaid with its own per-model preset (args in the first -- block). Each model is
    // independent — keep `params` unmutated so other models don't inherit this one's args.
    common_params first_model_params = params;
    if (cli_has_model_presets && !cli_load_result.model_presets.empty()) {
        cli_load_result.model_presets[0].apply_to_params(first_model_params);
        if (!cli_base_model_path.empty()) {
            first_model_params.model.path = cli_base_model_path;
        }
    }

    // setup communication child --> router, or to the SSE clients
    ctx_server.set_state_callback([&](server_state state, json payload) {
        if (managed) {
            role.notify_to_router(server_state_to_str(state), payload);
            return;
        }
        switch (state) {
            case SERVER_STATE_LOADING:  notify_status(SERVER_MODEL_STATUS_LOADING, {{"progress", payload}}); break;
            case SERVER_STATE_READY:    notify_status(SERVER_MODEL_STATUS_LOADED);                           break; // wakeup from sleeping
            case SERVER_STATE_SLEEPING: notify_status(SERVER_MODEL_STATUS_SLEEPING);                         break;
            default:                                                                                         break;
        }
    });

    notify_status(SERVER_MODEL_STATUS_LOADING);

    if (!ctx_server.load_model(first_model_params)) {
        notify_status(SERVER_MODEL_STATUS_UNLOADED, {{"exit_code", 1}});
        clean_up();
        ctx_http.join();
        SRV_ERR("%s", "exiting due to model loading error\n");
        return 1;
    }

    // For CLI -- separated models, autoload any unloaded models
    // Build a map from model name to its preset for applying preset-specific params
    std::map<std::string, const common_preset*> cli_preset_map;
    for (size_t i = 1; i < cli_load_result.model_presets.size(); i++) {
        const auto & mp = cli_load_result.model_presets[i];
        std::string id_str;
        mp.get_option("LLAMA_ARG_ID", id_str);
        std::string model_path;
        mp.get_option("LLAMA_ARG_MODEL", model_path);
        if (model_path.empty()) {
            mp.get_option("-m", model_path);
        }
        std::string preset_name = id_str.empty() ? std::filesystem::path(model_path).filename().string() : id_str;
        cli_preset_map[preset_name] = &mp;
    }

    if (cli_has_model_presets && params.models_autoload && model_manager) {
        std::vector<std::string> models_to_load;
        for (const auto & info : model_manager->get_all_meta()) {
            SRV_INF("autoload: checking model '%s' status=%d\n", info.name.c_str(), info.status);
            if (info.status == SERVER_MODEL_STATUS_UNLOADED && !info.name.empty()) {
                models_to_load.push_back(info.name);
            }
        }
        SRV_INF("autoload: %zu models to load on startup\n", models_to_load.size());
        if (!models_to_load.empty()) {
            // Account for already-loaded models (e.g., the base model loaded via ctx_server.load_model)
            size_t already_loaded = 0;
            for (const auto & info : model_manager->get_all_meta()) {
                if (info.status == SERVER_MODEL_STATUS_LOADED) {
                    already_loaded++;
                }
            }
            if (params.models_max > 0 && (int)(models_to_load.size() + already_loaded) > params.models_max) {
                size_t to_keep = params.models_max > (int)already_loaded ? params.models_max - already_loaded : 0;
                SRV_WRN("number of models to load on startup (%zu) exceeds models_max (%d), loading first %zu\n",
                    models_to_load.size(), params.models_max, to_keep);
                models_to_load.resize(to_keep);
            }
            for (const auto & model_name : models_to_load) {
                SRV_INF("(startup) loading model %s\n", model_name.c_str());
                // Apply preset-specific params if available
                common_params model_params = params;
                auto it = cli_preset_map.find(model_name);
                if (it != cli_preset_map.end()) {
                    it->second->apply_to_params(model_params);
                }
                model_manager->load(model_name, ctx_server, model_params);
            }
        }
    }

    // Cache models on startup (both CLI preset and non-CLI preset branches share this logic)
    if (model_manager) {
        if (params.models_cache.empty()) {
            // No argument: cache all models
            SRV_INF("%s", "caching all model GGUF files in page cache");
            model_manager->cache_all();
        } else {
            // Comma-separated list: cache only specified models
            std::vector<std::string> cache_names;
            for (auto & name : string_split<std::string>(params.models_cache, ',')) {
                name = string_strip(name);
                if (!name.empty()) {
                    cache_names.push_back(name);
                }
            }
            if (!cache_names.empty()) {
                for (const auto & name : cache_names) {
                    SRV_INF("caching model '%s'\n", name.c_str());
                    model_manager->cache(name);
                }
            }
        }
        // Also cache models with cache-on-startup preset
        for (const auto & info : model_manager->get_all_meta()) {
            if (!info.cached && !info.model_path.empty()) {
                // Check if this model has cache-on-startup set
                auto preset_it = cli_preset_map.find(info.name);
                if (preset_it != cli_preset_map.end()) {
                    std::string val;
                    if (preset_it->second->get_option(COMMON_ARG_PRESET_CACHE_ON_STARTUP, val)) {
                        if (common_arg_utils::is_truthy(val)) {
                            SRV_INF("caching model '%s' (cache-on-startup preset)\n", info.name.c_str());
                            model_manager->cache(info.name);
                        }
                    }
                }
            }
        }
    }

    // Create model manager if multi-model mode is enabled (non-CLI -- case)
    if (multi_model_enabled && !cli_has_model_presets) {
        model_manager = std::make_unique<server_model_manager>(params.models_max, params.models_autoload);

        // Load additional models from presets
        common_preset_context ctx_preset(LLAMA_EXAMPLE_SERVER);
        common_presets cached_models = ctx_preset.load_from_cache();
        common_presets local_models;
        if (!params.models_dir.empty()) {
            local_models = ctx_preset.load_from_models_dir(params.models_dir);
        }
        common_presets custom_presets;
        if (!params.models_preset.empty()) {
            common_preset global;
            custom_presets = ctx_preset.load_from_ini(params.models_preset, global);
        }

        // Cascade and merge presets (same logic as router mode)
        common_presets final_presets;
        for (const auto & [name, preset] : cached_models) {
            final_presets[name] = preset;
        }
        for (const auto & [name, preset] : local_models) {
            final_presets[name] = preset;
        }
        for (const auto & [name, custom] : custom_presets) {
            if (final_presets.find(name) != final_presets.end()) {
                common_preset & target = final_presets[name];
                target.merge(custom);
            } else {
                final_presets[name] = custom;
            }
        }

        // Create a base preset from CLI model params for merging
        common_preset base_preset;
        if (!params.model.path.empty()) {
            base_preset.set_option(ctx_preset, "LLAMA_ARG_MODEL", params.model.path);
        }

        // Apply base preset to all presets
        for (auto & [name, preset] : final_presets) {
            preset.merge(base_preset);
        }

        // Register additional models from presets
        std::vector<std::string> models_to_load;
        for (const auto & [name, preset] : final_presets) {
            // Skip the base model and empty names
            if (name == model_manager_base_model_name || name.empty()) {
                continue;
            }

            std::string model_path;
            preset.get_option("LLAMA_ARG_MODEL", model_path);
            if (model_path.empty()) {
                // Try alternate key
                preset.get_option("-m", model_path);
            }
            if (model_path.empty()) {
                SRV_WRN("presets '%s': no model path defined, skipping\n", name.c_str());
                continue;
            }

            server_model_info info;
            info.name = name;
            info.model_path = model_path;
            info.status = SERVER_MODEL_STATUS_UNLOADED;
            info.last_used = 0;

            // Parse --alias and --tags from preset
            std::string alias_str;
            if (preset.get_option("LLAMA_ARG_ALIAS", alias_str)) {
                std::stringstream ss(alias_str);
                std::string token;
                while (std::getline(ss, token, ',')) {
                    token = string_strip(token);
                    if (!token.empty()) {
                        info.aliases.insert(token);
                    }
                }
            }
            std::string tag_str;
            if (preset.get_option("LLAMA_ARG_TAGS", tag_str)) {
                std::stringstream ss(tag_str);
                std::string token;
                while (std::getline(ss, token, ',')) {
                    token = string_strip(token);
                    if (!token.empty()) {
                        info.tags.insert(token);
                    }
                }
            }

            info.preset = preset;
            model_manager->add_model(std::move(info));

            // Check autoload
            std::string val;
            if (preset.get_option(COMMON_ARG_PRESET_LOAD_ON_STARTUP, val)) {
                if (common_arg_utils::is_truthy(val)) {
                    models_to_load.push_back(name);
                }
            }
        }

        // Register the base model (non-router multi-model mode)
        if (!model_manager_base_model_name.empty()) {
            server_model_info base_info;
            base_info.name = model_manager_base_model_name;
            base_info.model_path = params.model.path;
            base_info.aliases = params.model_alias;
            base_info.tags = params.model_tags;
            base_info.status = SERVER_MODEL_STATUS_LOADED;
            base_info.last_used = ggml_time_ms();
            base_info.preset = base_preset;
            model_manager->add_model(std::move(base_info));
        }

        // Log available models
        SRV_INF("Available models (%zu)\n", model_manager->get_all_meta().size());
        for (const auto & info : model_manager->get_all_meta()) {
            SRV_INF("  %s (%s)\n", info.name.c_str(),
                info.status == SERVER_MODEL_STATUS_LOADED ? "loaded" :
                info.status == SERVER_MODEL_STATUS_LOADING ? "loading" : "unloaded");
        }

        // Load autoload models (respecting models_max)
        // If --models-autoload is true, also load all registered models that aren't already loaded
        if (params.models_autoload) {
            for (const auto & info : model_manager->get_all_meta()) {
                if (info.status == SERVER_MODEL_STATUS_UNLOADED && !info.name.empty()) {
                    models_to_load.push_back(info.name);
                }
            }
        }
        if (!models_to_load.empty()) {
            // Account for already-loaded models (e.g., the base model loaded via ctx_server.load_model)
            size_t already_loaded = 0;
            for (const auto & info : model_manager->get_all_meta()) {
                if (info.status == SERVER_MODEL_STATUS_LOADED) {
                    already_loaded++;
                }
            }
            if (params.models_max > 0 && (int)(models_to_load.size() + already_loaded) > params.models_max) {
                size_t to_keep = params.models_max > (int)already_loaded ? params.models_max - already_loaded : 0;
                SRV_WRN("number of models to load on startup (%zu) exceeds models_max (%d), loading first %zu\n",
                    models_to_load.size(), params.models_max, to_keep);
                models_to_load.resize(to_keep);
            }
            for (const auto & model_name : models_to_load) {
                SRV_INF("(startup) loading model %s\n", model_name.c_str());
                // Apply preset-specific params if available
                common_params model_params = params;
                auto preset_it = final_presets.find(model_name);
                if (preset_it != final_presets.end()) {
                    preset_it->second.apply_to_params(model_params);
                }
                model_manager->load(model_name, ctx_server, model_params);
            }
        }

        // Cache models on startup
        if (params.models_cache.empty()) {
            // No argument: cache all models
            SRV_INF("%s", "caching all model GGUF files in page cache");
            model_manager->cache_all();
        } else {
            // Comma-separated list: cache only specified models
            std::vector<std::string> cache_names;
            for (auto & name : string_split<std::string>(params.models_cache, ',')) {
                name = string_strip(name);
                if (!name.empty()) {
                    cache_names.push_back(name);
                }
            }
            if (!cache_names.empty()) {
                for (const auto & name : cache_names) {
                    SRV_INF("caching model '%s'\n", name.c_str());
                    model_manager->cache(name);
                }
            }
        }
        // Also cache models with cache-on-startup preset
        for (const auto & info : model_manager->get_all_meta()) {
            if (!info.cached && !info.model_path.empty()) {
                auto preset_it = final_presets.find(info.name);
                if (preset_it != final_presets.end()) {
                    std::string val;
                    if (preset_it->second.get_option(COMMON_ARG_PRESET_CACHE_ON_STARTUP, val)) {
                        if (common_arg_utils::is_truthy(val)) {
                            SRV_INF("caching model '%s' (cache-on-startup preset)\n", info.name.c_str());
                            model_manager->cache(info.name);
                        }
                    }
                }
            }
        }
    }

    // /models/load and /models/unload registration:
    //   - model_manager present (router-less multi-model or CLI -- presets): dispatch by name
    //   - single-model mode: operate on ctx_server directly so VRAM can be freed/restored
    if (model_manager) {
        // Wire up model_manager pointer to routes
        routes.set_model_manager(model_manager.get());

        // Register /models/load and /models/unload endpoints
        ctx_http.post("/models/load", ex_wrapper([model_mgr = model_manager.get(), &ctx_server, &params, model_manager_base_model_name](const server_http_req & req) -> server_http_res_ptr {
            auto res = std::make_unique<server_http_res>();
            json body = req.body.empty() ? json::object() : json::parse(req.body);
            std::string name = json_value(body, "model", std::string());
            std::string path = json_value(body, "path", std::string());

            // No identifier: reload the set captured by the most recent
            // unload-all (POST /models/unload with no body).
            if (name.empty() && path.empty()) {
                auto to_load = model_mgr->take_last_unloaded();
                if (to_load.empty()) {
                    res->status = 400;
                    res->data = safe_json_to_str({{"error", format_error_response("no previously unloaded models to reload", ERROR_TYPE_INVALID_REQUEST)}});
                    return res;
                }
                json loaded = json::array();
                for (const auto & mname : to_load) {
                    common_params load_params = params;
                    auto preset = model_mgr->get_preset(mname);
                    if (preset.has_value()) {
                        preset->apply_to_params(load_params);
                    }
                    model_mgr->load(mname, ctx_server, load_params);
                    loaded.push_back(mname);
                }
                res_ok(res, {{"success", true}, {"loaded", loaded}});
                return res;
            }

            // If a path is provided, register the model first
            if (!path.empty() && !model_mgr->has_model(name)) {
                server_model_info info;
                info.name = name;
                info.model_path = path;
                info.status = SERVER_MODEL_STATUS_UNLOADED;
                model_mgr->add_model(std::move(info));
            }

            if (!model_mgr->has_model(name)) {
                res->status = 404;
                res->data = safe_json_to_str({{"error", format_error_response("model not found", ERROR_TYPE_NOT_FOUND)}});
                return res;
            }

            // Check if already loaded
            auto meta = model_mgr->get_meta(name);
            if (meta.has_value() && meta->is_ready()) {
                res->status = 400;
                res->data = safe_json_to_str({{"error", format_error_response("model already loaded", ERROR_TYPE_INVALID_REQUEST)}});
                return res;
            }

            // For arbitrary path loads, update params
            common_params load_params = params;
            if (!path.empty()) {
                load_params.model.path = path;
            }

            // Apply model preset (e.g. --reasoning, --chat-template-kwargs, etc.)
            auto preset = model_mgr->get_preset(name);
            if (preset.has_value()) {
                preset->apply_to_params(load_params);
            }

            // Load the model via model manager (handles LRU eviction)
            model_mgr->load(name, ctx_server, load_params);
            res_ok(res, {{"success", true}});
            return res;
        }));

        ctx_http.post("/models/unload", ex_wrapper([model_mgr2 = model_manager.get(), &ctx_server](const server_http_req & req) -> server_http_res_ptr {
            auto res = std::make_unique<server_http_res>();
            json body = req.body.empty() ? json::object() : json::parse(req.body);
            std::string name = json_value(body, "model", std::string());

            // No identifier: unload every running model and remember the set
            // so a subsequent POST /models/load with no body restores it.
            if (name.empty()) {
                auto unloaded = model_mgr2->unload_all_running(ctx_server);
                res_ok(res, {{"success", true}, {"unloaded", unloaded}});
                return res;
            }

            if (!model_mgr2->has_model(name)) {
                res->status = 404;
                res->data = safe_json_to_str({{"error", format_error_response("model not found", ERROR_TYPE_NOT_FOUND)}});
                return res;
            }

            model_mgr2->unload(name, ctx_server);
            res_ok(res, {{"success", true}});
            return res;
        }));

        ctx_http.post("/models/cache", ex_wrapper([model_mgr3 = model_manager.get()](const server_http_req & req) -> server_http_res_ptr {
            auto res = std::make_unique<server_http_res>();
            json body = json::parse(req.body);
            std::string name = json_value(body, "model", std::string());

            if (name.empty()) {
                res->status = 400;
                res->data = safe_json_to_str({{"error", format_error_response("model name is required", ERROR_TYPE_INVALID_REQUEST)}});
                return res;
            }

            if (!model_mgr3->has_model(name)) {
                res->status = 404;
                res->data = safe_json_to_str({{"error", format_error_response("model not found", ERROR_TYPE_NOT_FOUND)}});
                return res;
            }

            model_mgr3->cache(name);
            res_ok(res, {{"success", true}});
            return res;
        }));

        // Update /models endpoint for multi-model listing
        routes.get_models = ex_wrapper([model_mgr = model_manager.get(), &routes](const server_http_req & req) -> server_http_res_ptr {
            auto res = std::make_unique<server_http_res>();

            // For multi-model mode, return both available and loaded models
            if (model_mgr) {
                json models_json = json::array();
                std::time_t t = std::time(0);

                auto all_models = model_mgr->get_all_meta();
                for (const auto & info : all_models) {
                    json status {
                        {"value", server_model_status_to_string(info.status)},
                        {"cached", info.cached},
                    };
                    if (info.status == SERVER_MODEL_STATUS_LOADED) {
                        status["args"] = {{"-m", info.model_path}};
                    }
                    models_json.push_back(json {
                        {"id", info.name},
                        {"aliases", info.aliases},
                        {"tags", info.tags},
                        {"object", "model"},
                        {"owned_by", "llamacpp"},
                        {"created", t},
                        {"status", status},
                    });
                }

                res_ok(res, {{"data", models_json}, {"object", "list"}});
            } else {
                // Single model mode: use existing handler
                return routes.get_models(req);
            }
            return res;
        });
    } else {
        // Single-model mode: free VRAM in place, keep prompt_cache in RAM warm.
        ctx_http.post("/models/unload", ex_wrapper([&ctx_server](const server_http_req &) -> server_http_res_ptr {
            auto res = std::make_unique<server_http_res>();
            ctx_server.unload_current_model();
            res_ok(res, {{"success", true}});
            return res;
        }));

        ctx_http.post("/models/load", ex_wrapper([&ctx_server, &params](const server_http_req &) -> server_http_res_ptr {
            auto res = std::make_unique<server_http_res>();
            if (!ctx_server.load_model(params)) {
                res->status = 500;
                res->data = safe_json_to_str({{"error", format_error_response("failed to load model", ERROR_TYPE_SERVER)}});
                return res;
            }
            res_ok(res, {{"success", true}});
            return res;
        }));
    }


    routes.update_meta(ctx_server);
    ctx_http.is_ready.store(true);

    SRV_INF("%s", "model loaded\n");

    json info = routes.get_model_info();
    json memory;
    if (const auto * ll_ctx = ctx_server.get_llama_context()) {
        memory = server_model_memory(llama_n_ctx(ll_ctx), common_memory_breakdown_rows(ll_ctx)).to_json();
    }

    {
        json data = {{"info", info}};
        if (!memory.is_null()) {
            data["memory"] = memory;
        }
        notify_status(SERVER_MODEL_STATUS_LOADED, data);
    }

    shutdown_handler = [&](int) {
        sse_stopping.store(true);
        mcp_mgr.shutdown();
        // this will unblock start_loop()
        ctx_server.terminate();
    };

    server_signal_handlers sig_handlers;
    if (opts.install_signal_handlers) {
        sig_handlers.install();
    }

    server_connect connect_proc;
    if (!server_on_listening(ctx_http, params, connect_proc)) {
        ctx_http.stop();
        ctx_http.join();
        clean_up();
        return 1;
    }

    // optionally, notify router server that this instance is ready
    std::thread monitor_thread;
    if (managed) {
        monitor_thread = role.setup(shutdown_handler);
        // the router tracks device memory from these reports
        if (!memory.is_null()) {
            info["memory"] = memory;
        }
        role.notify_to_router(server_state_to_str(SERVER_STATE_READY), info);
    }

    // this call blocks the main thread until queue_tasks.terminate() is called
    ctx_server.start_loop();

    clean_up();
    ctx_http.join();
    if (monitor_thread.joinable()) {
        monitor_thread.join();
    }

    auto * ll_ctx = ctx_server.get_llama_context();
    if (ll_ctx != nullptr) {
        common_memory_breakdown_print(ll_ctx);
    }

    return 0;
}

//
// entry points
//

static int server_run(common_params & params, int argc, char ** argv, server_role & role, const server_run_opts & opts) {
    common_models_handler models_handler;

    // -hf may name a preset repo, which makes this a router: settle that before deciding the role
    if (opts.resolve_model && !params.model.hf_repo.empty()) {
        try {
            models_handler = common_models_handler_init(params, LLAMA_EXAMPLE_SERVER);
            if (common_models_handler_is_preset_repo(models_handler)) {
                // apply the preset and start the server in router mode
                common_models_handler_apply(models_handler, params);
            }
        } catch (const std::exception & e) {
            SRV_ERR("failed to fetch model metadata: %s\n", e.what());
            return 1;
        }
    }

    // models can also be passed as `--`-separated blocks on the command line
    common_preset_load_result cli_load_result;
    if (argv != nullptr) {
        common_preset_context ctx_preset_cli(LLAMA_EXAMPLE_SERVER);
        cli_load_result = ctx_preset_cli.load_from_args(argc, argv);
    }

    const server_role_type role_type = server_role_detect(params, role, !cli_load_result.model_presets.empty());

    // only an instance loads a model; the others must not touch the GPU, so skip the
    // device enumeration for them and the CUDA primary context stays uncreated
    common_params_print_info(params, role_type == SERVER_ROLE_INSTANCE);

    if (!server_prepare_params(params, role_type)) {
        return 1;
    }

    switch (role_type) {
        case SERVER_ROLE_DOWNLOAD: return server_run_download(params, role);
        case SERVER_ROLE_MEASURE:  return server_run_measure(params, role, models_handler);
        case SERVER_ROLE_ROUTER:   return server_run_router(params, argc, argv, opts);
        case SERVER_ROLE_INSTANCE: return server_run_instance(params, role, models_handler, cli_load_result, opts);
    }

    GGML_ABORT("invalid server role");
}

int llama_server(int argc, char ** argv) {
    server_role role;

    std::setlocale(LC_NUMERIC, "C");

#ifndef _WIN32
    // Ignore SIGPIPE so the server does not crash if a child (MCP server, tools runtime) exits while we are writing to its stdin
    signal(SIGPIPE, SIG_IGN);
#endif

    // own arguments required by this example
    common_params params;

    common_init();

    // start the stream session manager GC right after common init, before any HTTP route can
    // touch it. lifecycle is symmetric, stop_gc() runs in clean_up() before backend free
    server_stream_session_manager_start();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }

    SRV_INF("%s", "initializing ...\n");

    llama_backend_init();
    llama_numa_init(params.numa);

    const int result = server_run(params, argc, argv, role, server_run_opts{});
    common_log_flush(common_log_main());
    return result;
}

int llama_server(common_params & params, int argc, char ** argv) {
    // embedded in llama-cli: it handles the signals, and the model is resolved already
    server_run_opts opts;
    opts.install_signal_handlers = false;
    opts.resolve_model           = false;

    server_role role;
    return server_run(params, argc, argv, role, opts);
}
