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

#include <atomic>
#include <clocale>
#include <exception>
#include <filesystem>
#include <signal.h>
#include <thread> // for std::thread::hardware_concurrency

#if defined(_WIN32)
#include <windows.h>
#endif

static std::function<void(int)> shutdown_handler;
static std::atomic_flag is_terminating = ATOMIC_FLAG_INIT;

static inline void signal_handler(int signal) {
    if (is_terminating.test_and_set()) {
        // in case it hangs, we can force terminate the server by hitting Ctrl+C twice
        // this is for better developer experience, we can remove when the server is stable enough
        fprintf(stderr, "Received second interrupt, terminating immediately.\n");
        exit(1);
    }

    shutdown_handler(signal);
}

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

int llama_server(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

#ifndef _WIN32
    // Ignore SIGPIPE so the server does not crash if an MCP child exits while we are writing to its stdin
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

    llama_backend_init();
    llama_numa_init(params.numa);

    return llama_server(params, argc, argv);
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

int llama_server(common_params & params, int argc, char ** argv) {
    bool is_run_by_cli = (argv == nullptr);

    common_models_handler models_handler;

    // note: router mode also accepts -hf remote-preset, so we need to check that first
    if (!is_run_by_cli && !params.model.hf_repo.empty()) {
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
    if (!is_run_by_cli) {
        common_preset_context ctx_preset_cli(LLAMA_EXAMPLE_SERVER);
        cli_load_result = ctx_preset_cli.load_from_args(argc, argv);
    }
    const bool cli_has_model_presets = !cli_load_result.model_presets.empty();

    // router server never loads a model and must not touch the GPU
    const bool is_router_server = params.model.path.empty()
                               && params.model.hf_repo.empty()
                               && params.model.docker_repo.empty()
                               && !cli_has_model_presets;

    // skip device enumeration so the CUDA primary context stays uncreated
    common_params_print_info(params, !is_router_server);

    if (!is_router_server) {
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

    // for consistency between server router mode and single-model mode, we set the same model name as alias
    auto model_name = params.model.get_name();
    if (params.model_alias.empty() && !model_name.empty()) {
        params.model_alias.insert(model_name);
    }

    // note: this is guaranteed to out-live ctx_http and tools
    server_mcp mcp_mgr;

    // struct that contains llama context and inference
    server_context ctx_server;

    server_http_context ctx_http;
    if (!ctx_http.init(params)) {
        SRV_ERR("%s", "failed to initialize HTTP server\n");
        return 1;
    }

    // Multi-model manager for non-router mode
    std::unique_ptr<server_model_manager> model_manager;
    std::string model_manager_base_model_name;

    //
    // Router
    //

    // register API routes
    server_child child; // only used in non-router mode
    server_routes routes(params, ctx_server);
    server_tools tools;

    std::optional<server_models_routes> models_routes{};
    if (is_router_server) {
        // setup server instances manager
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
        routes.post_anthropic_messages     = models_routes->proxy_post;
        routes.post_anthropic_count_tokens = models_routes->proxy_post;
        routes.post_infill                 = models_routes->proxy_post;
        routes.post_embeddings             = models_routes->proxy_post;
        routes.post_embeddings_oai         = models_routes->proxy_post;
        routes.post_rerank                 = models_routes->proxy_post;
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
    }

    ctx_http.get ("/health",                   ex_wrapper(routes.get_health)); // public endpoint (no API key check)
    ctx_http.get ("/v1/health",                ex_wrapper(routes.get_health)); // public endpoint (no API key check)
    ctx_http.get ("/metrics",                  ex_wrapper(routes.get_metrics));
    ctx_http.get ("/props",                    ex_wrapper(routes.get_props));
    ctx_http.post("/props",                    ex_wrapper(routes.post_props));
    ctx_http.get ("/models",                   ex_wrapper(routes.get_models)); // public endpoint (no API key check)
    ctx_http.get ("/v1/models",                ex_wrapper(routes.get_models)); // public endpoint (no API key check)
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
    ctx_http.post("/v1/messages",              ex_wrapper(routes.post_anthropic_messages)); // anthropic messages API
    ctx_http.post("/infill",                   ex_wrapper(routes.post_infill));
    ctx_http.post("/embedding",                ex_wrapper(routes.post_embeddings)); // legacy
    ctx_http.post("/embeddings",               ex_wrapper(routes.post_embeddings));
    ctx_http.post("/v1/embeddings",            ex_wrapper(routes.post_embeddings_oai));
    ctx_http.post("/rerank",                   ex_wrapper(routes.post_rerank));
    ctx_http.post("/reranking",                ex_wrapper(routes.post_rerank));
    ctx_http.post("/v1/rerank",                ex_wrapper(routes.post_rerank));
    ctx_http.post("/v1/reranking",             ex_wrapper(routes.post_rerank));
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

    // resumable streaming: a child binds the local session factories, the router binds
    // proxies that resolve the owning child, see server-stream.h
    server_http_context::handler_t stream_get_h;
    server_http_context::handler_t streams_lookup_h;
    server_http_context::handler_t stream_delete_h;
    if (is_router_server) {
        stream_get_h     = models_routes->router_stream_get;
        streams_lookup_h = models_routes->router_streams_lookup;
        stream_delete_h  = models_routes->router_stream_delete;
    } else {
        stream_get_h     = server_stream_make_get_handler();
        streams_lookup_h = server_stream_make_lookup_handler();
        stream_delete_h  = server_stream_make_delete_handler();
    }
    ctx_http.get ("/v1/stream",                ex_wrapper(stream_get_h));
    ctx_http.post("/v1/streams/lookup",        ex_wrapper(streams_lookup_h));
    ctx_http.del ("/v1/stream",                ex_wrapper(stream_delete_h));

    // Google Cloud Platform (Vertex AI) compat
    ctx_http.register_gcp_compat();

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
        SRV_WRN("%s", "-----------------\n");
        SRV_WRN("%s", "CORS is set to allow all origins ('*') and no API key is set\n");
        SRV_WRN("%s", "this can be a security risk (cross-origin attacks)\n");
        SRV_WRN("%s", "more info: https://github.com/ggml-org/llama.cpp/pull/25655\n");
        SRV_WRN("%s", "-----------------\n");
    }

    // CORS proxy (EXPERIMENTAL, only used by the Web UI for MCP)
    std::vector<std::string> warn_names;
    if (is_router_server) {
        warn_names.push_back("router mode");
    }

    if (params.ui_mcp_proxy) {
        ctx_http.get ("/cors-proxy",      ex_wrapper(proxy_handler_get));
        ctx_http.post("/cors-proxy",      ex_wrapper(proxy_handler_post));
        warn_names.push_back("MCP proxy (experimental)");
    } else {
        ctx_http.get ("/cors-proxy",      ex_wrapper(res_403));
        ctx_http.post("/cors-proxy",      ex_wrapper(res_403));
    }

    try {
        mcp_mgr.start(params);
    } catch (const std::exception & e) {
        SRV_ERR("MCP starting failed: %s\n", e.what());
        return 1;
    }

    if (!params.server_tools.empty() || !mcp_mgr.empty()) {
        try {
            tools.setup(params.server_tools, mcp_mgr);
        } catch (const std::exception & e) {
            SRV_ERR("tools setup failed: %s\n", e.what());
            return 1;
        }
        ctx_http.get ("/tools",           ex_wrapper(tools.handle_get));
        ctx_http.post("/tools",           ex_wrapper(tools.handle_post));
        if (!params.server_tools.empty()) {
            warn_names.push_back("built-in tools (experimental)");
        }
        if (!mcp_mgr.empty()) {
            warn_names.push_back("MCP servers (experimental)");
        }
    } else {
        ctx_http.get ("/tools",           ex_wrapper(res_403));
        ctx_http.post("/tools",           ex_wrapper(res_403));
    }

    if (warn_names.size() > 0) {
        SRV_WRN("%s", "-----------------\n");
        SRV_WRN("%s", "the following feature(s) are enabled:\n");
        for (const auto & name : warn_names) {
            SRV_WRN("    %s\n", name.c_str());
        }
        SRV_WRN("%s", "do not expose the server to untrusted environments\n");
        SRV_WRN("%s", "-----------------\n");
    }

    //
    // Handle downloading model
    //

    if (child.is_child() && child.get_mode() == SERVER_CHILD_MODE_DOWNLOAD) {
        return child.run_download(params);
    } else if (!is_router_server && !is_run_by_cli) {
        // single-model mode (NOT spawned by router)
        // if this is invoked by CLI, model downloading should be already handled
        try {
            common_models_handler_apply(models_handler, params);
        } catch (const std::exception & e) {
            SRV_ERR("failed to download model: %s\n", e.what());
            return 1;
        }
    }

    //
    // Start the server
    //

    std::function<void()> clean_up;

    if (is_router_server) {
        SRV_INF("%s", "starting server in router mode. models will be automatically loaded on-demand\n");

        clean_up = [&models_routes, &mcp_mgr]() {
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

    } else {
        // Non-router mode: load model directly
        // Check if multi-model support is enabled
        // Also check if -- separator was used with multiple models
        bool multi_model_enabled = params.models_max > 1 || !params.models_preset.empty() || !params.models_dir.empty() || cli_has_model_presets;

        if (multi_model_enabled) {
            LOG_INF("%s: starting multi-model server (models_max=%d)\n", __func__, params.models_max);
        } else {
            LOG_INF("%s: starting single-model server\n", __func__);
        }

        // setup clean up function, to be called before exit
        clean_up = [&ctx_http, &ctx_server, &mcp_mgr, &model_manager]() {
            SRV_INF("%s: cleaning up before exit...\n", __func__);
            // stop the session GC first, it finalizes live sessions and wakes pending readers
            server_stream_session_manager_stop();
            ctx_http.stop();
            ctx_server.terminate();
            mcp_mgr.shutdown();
            if (model_manager) {
                model_manager->unload_all(ctx_server);
            }
            llama_backend_free();
        };

        // start the HTTP server before loading the model to be able to serve /health requests
        if (!ctx_http.start()) {
            clean_up();
            SRV_ERR("%s", "exiting due to HTTP server error\n");
            return 1;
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

        // load the model
        SRV_INF("%s", "loading model\n");

        // setup communication child --> router if necessary
        if (child.is_child()) {
            ctx_server.set_state_callback([&](server_state state, json payload) {
                child.notify_to_router(server_state_to_str(state), payload);
            });
        }

        if (!ctx_server.load_model(first_model_params)) {
            clean_up();
            if (ctx_http.thread.joinable()) {
                ctx_http.thread.join();
            }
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

        shutdown_handler = [&](int) {
            mcp_mgr.shutdown();
            // this will unblock start_loop()
            ctx_server.terminate();
        };
    }

    // register signal handler if not running by CLI
    if (!is_run_by_cli) {
#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__))
        struct sigaction sigint_action;
        sigint_action.sa_handler = signal_handler;
        sigemptyset (&sigint_action.sa_mask);
        sigint_action.sa_flags = 0;
        sigaction(SIGINT, &sigint_action, NULL);
        sigaction(SIGTERM, &sigint_action, NULL);
#elif defined (_WIN32)
        auto console_ctrl_handler = +[](DWORD ctrl_type) -> BOOL {
            return (ctrl_type == CTRL_C_EVENT) ? (signal_handler(SIGINT), true) : false;
        };
        SetConsoleCtrlHandler(reinterpret_cast<PHANDLER_ROUTINE>(console_ctrl_handler), true);
#endif
    }

    SRV_INF("listening on %s\n", ctx_http.listening_address.c_str());

    // TODO: remove this in the future
    // check the string to also handle the .sock case
    if (string_ends_with(ctx_http.listening_address, ":8080")) {
        SRV_WRN("%s", "NOTICE: server default port will be changed to :9931 in a future release\n");
        SRV_WRN("%s", "        ref: https://github.com/ggml-org/llama.cpp/pull/26508\n");
    }

    if (is_router_server) {
        if (!params.models_preset_hf.empty()) {
            SRV_WRN(      "NOTE: using preset.ini from HF repo '%s'\n", params.models_preset_hf.c_str());
            SRV_WRN("%s", "      please only use presets that you can trust! Unknown presets may be unsafe\n");
        }

        if (ctx_http.thread.joinable()) {
            ctx_http.thread.join(); // keep the main thread alive
        }

        // when the HTTP server stops, clean up and exit
        clean_up();
    } else {
        // optionally, notify router server that this instance is ready
        std::thread monitor_thread;
        if (child.is_child()) {
            monitor_thread = child.setup(shutdown_handler);
            child.notify_to_router(server_state_to_str(SERVER_STATE_READY), routes.get_model_info());
        }

        // this call blocks the main thread until queue_tasks.terminate() is called
        ctx_server.start_loop();

        clean_up();
        if (ctx_http.thread.joinable()) {
            ctx_http.thread.join();
        }
        if (monitor_thread.joinable()) {
            monitor_thread.join();
        }

        auto * ll_ctx = ctx_server.get_llama_context();
        if (ll_ctx != nullptr) {
            common_memory_breakdown_print(ll_ctx);
        }
    }

    return 0;
}
