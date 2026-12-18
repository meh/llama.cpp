#pragma once

#include "server-http.h"
#include "server-task.h"
#include "server-queue.h"

#include "json.h"

#include <cstddef>
#include <atomic>
#include <memory>
#include <shared_mutex>
#include <mutex>
#include <set>

class server_model_manager; // forward declaration

struct server_context_impl; // private implementation
struct mtmd_helper_video_decoder; // see mtmd-helper.h

struct server_context_meta {
    std::string build_info;
    std::string model_name;
    std::set<std::string> model_aliases;
    std::set<std::string> model_tags;
    std::string model_path;
    std::vector<std::string> model_output_modalities; // output modalities for GET /models
    bool has_mtmd;
    bool has_inp_image;
    bool has_inp_audio;
    bool has_inp_video;
    bool has_cap_chat;
    bool has_cap_tts;
    bool has_audio_stream; // realtime transcription, see mtmd_support_audio_stream()
    std::vector<std::string> tts_voices; // predefined voices of the audio generation model
    json json_ui_settings;
    int slot_n_ctx;
    enum llama_pooling_type pooling_type;

    // chat params
    server_chat_params & chat_params;
    json chat_template_caps;

    // tokens
    std::string bos_token_str;
    std::string eos_token_str;
    llama_token fim_pre_token;
    llama_token fim_sub_token;
    llama_token fim_mid_token;
    llama_token fim_pad_token;
    llama_token fim_rep_token;
    llama_token fim_sep_token;

    // sampling
    std::vector<llama_logit_bias> logit_bias_eog;

    // model meta
    enum llama_vocab_type model_vocab_type;
    int32_t model_vocab_n_tokens;
    int32_t model_n_ctx_train;
    int32_t model_n_embd_inp;
    uint64_t model_n_params;
    uint64_t model_size;
    std::string model_ftype;

    // the params the loaded model was started with: the global args overlaid with
    // its own per-model preset. Requests take their defaults from these, so that
    // e.g. a --temp in a model's -- block applies to that model only
    std::shared_ptr<const common_params> model_params;
};

using server_state_callback_t = std::function<void(server_state, json /* payload */)>;

struct server_context {
    std::unique_ptr<server_context_impl> impl;

    server_context();
    ~server_context();

    // load the model and initialize llama_context
    // returns true on success
    bool load_model(common_params & params);

    // Load a new model (destroys current model if any, then loads new one)
    // Blocks until all slots are idle (SLOT_STATE_IDLE) before swapping
    // Returns true on success
    bool swap_model(const common_params & params);

    // Unload the current model (keeps context alive, clears model/slots)
    // Blocks until all slots are idle before destroying
    void unload_current_model();

    // swap the model from the main loop; blocks until the swap is done
    bool post_swap(const common_params & params);

    // pin the loaded model while a handler uses it; a swap waits for these to drain
    std::shared_lock<std::shared_mutex> lock_model_use();

    // Check if a model is currently loaded
    bool has_model_loaded() const;

    // Get the currently loaded model's name
    std::string get_current_model_name() const;

    // Get the currently loaded model's path
    std::string get_current_model_path() const;

    // Get the currently loaded model's chat params
    const server_chat_params& get_chat_params() const;

    // this function will block main thread until termination
    void start_loop();

    // terminate main loop (will unblock start_loop), readers waiting for a result get an error
    void terminate();

    // get the underlaying llama_context, can return nullptr if sleeping
    // not thread-safe, should only be used from the main thread
    llama_context * get_llama_context() const;

    // get a new response reader, used by CLI application
    server_response_reader get_response_reader();

    // get server metadata (read-only), can only be called after load_model()
    // not thread-safe, should only be used from the main thread
    server_context_meta get_meta() const;

    // note: must be set before load_model() is called
    void set_state_callback(server_state_callback_t callback);

    // decode video with a custom decoder instead of ffmpeg, the decoder must outlive the server
    // note: must be set before load_model() is called
    void set_video_decoder(const mtmd_helper_video_decoder * decoder);
};


// forward declarations
struct server_res_generator;

struct server_routes {
    friend struct server_context_impl;
    server_routes(const common_params & params, server_context & ctx_server, server_model_manager * model_manager = nullptr);

    // Get metadata from the public server_context (for use in handlers)
    server_context_meta get_ctx_meta() const;

    // Get the public server_context reference (for model swap operations)
    server_context& get_ctx_server() const {
        return ctx_server_ref;
    }

    void init_routes();
    void set_model_manager(server_model_manager * mm) { model_manager = mm; }

    void update_meta(const server_context & ctx_server) {
        meta_store(ctx_server.get_meta());
    }

    // a model swap can replace the metadata while another request reads it, so
    // readers take a snapshot and writers publish a new one
    std::shared_ptr<const server_context_meta> meta_ref() const {
        return std::atomic_load(&meta);
    }

    // the defaults for a request to the model described by the meta snapshot,
    // falling back to the global args when no model has been loaded yet
    const common_params & params_for(const server_context_meta & m) const {
        return m.model_params ? *m.model_params : params;
    }

    void meta_store(server_context_meta m) {
        std::atomic_store(&meta, std::shared_ptr<const server_context_meta>(
                    std::make_shared<const server_context_meta>(std::move(m))));
    }

    // handlers using lambda function, so that they can capture `this` without `std::bind`
    // they won't be called until ctx_http.is_ready is set to true
    server_http_context::handler_t get_health;
    server_http_context::handler_t get_metrics;
    server_http_context::handler_t get_slots;
    server_http_context::handler_t post_slots;
    server_http_context::handler_t get_props;
    server_http_context::handler_t post_props;
    server_http_context::handler_t post_infill;
    server_http_context::handler_t post_completions;
    server_http_context::handler_t post_completions_oai;
    server_http_context::handler_t post_chat_completions;
    server_http_context::handler_t post_chat_completions_tok;
    server_http_context::handler_t post_control;
    server_http_context::handler_t post_responses_oai;
    server_http_context::handler_t post_responses_tok_oai;
    server_http_context::handler_t post_transcriptions_oai;
    server_http_context::ws_handler_t ws_realtime;
    server_http_context::handler_t post_anthropic_messages;
    server_http_context::handler_t post_anthropic_count_tokens;
    server_http_context::handler_t post_apply_template;
    server_http_context::handler_t get_models;
    server_http_context::handler_t post_tokenize;
    server_http_context::handler_t post_detokenize;
    server_http_context::handler_t post_embeddings;
    server_http_context::handler_t post_embeddings_oai;
    server_http_context::handler_t post_rerank;
    server_http_context::handler_t post_tts;
    server_http_context::handler_t post_speech_oai;
    server_http_context::handler_t post_systemone;
    server_http_context::handler_t get_lora_adapters;
    server_http_context::handler_t post_lora_adapters;

    // to be used in router mode
    json get_model_info() const;

private:
    // the caller passes its own response, so the model pin taken by select_model
    // stays with the request instead of being dropped here
    std::unique_ptr<server_res_generator> handle_completions_impl(
            std::unique_ptr<server_res_generator> res,
            const server_http_req & req,
            server_task_type type,
            const json & data,
            const std::vector<raw_buffer> & files,
            task_response_type res_type,
            const common_chat_session & chat_session = {});
    std::unique_ptr<server_res_generator> handle_slots_save(const server_http_req & req, int id_slot);
    std::unique_ptr<server_res_generator> handle_slots_restore(const server_http_req & req, int id_slot);
    std::unique_ptr<server_res_generator> handle_slots_erase(const server_http_req &, int id_slot);
    std::unique_ptr<server_res_generator> handle_embeddings_impl(std::unique_ptr<server_res_generator> res, const server_http_req & req, task_response_type res_type);
    std::unique_ptr<server_res_generator> handle_rerank_impl(std::unique_ptr<server_res_generator> res, const server_http_req & req);
    std::unique_ptr<server_res_generator> handle_tts_impl(const server_http_req & req, json body);
    std::unique_ptr<server_res_generator> handle_count_tokens(const server_http_req & req, task_response_type res_type);

    // late-initialized; always read through meta_ref() / written through meta_store()
    std::shared_ptr<const server_context_meta> meta;

    const common_params & params;
    server_context_impl & ctx_server;

    // the public handle is needed for model swap operations
    server_context & ctx_server_ref;
    server_model_manager * model_manager;

    server_queue & queue_tasks;
    server_response & queue_results;
    std::unique_ptr<server_res_generator> create_response(bool bypass_sleep = false);

    // resolves the "model" field of a request; fills res and returns false when unknown
    bool select_model(const json & body, server_res_generator & res, std::string & name_out);

    // makes the requested model the loaded one; false when it could not be loaded
    std::function<bool(const std::string &)> swap_if_needed_fn;

    // cached responses, to be used during sleep
    std::mutex     mutex_cache;
    json           cached_models  = nullptr;
    json           cached_props   = nullptr;
    server_metrics cached_metrics;
    // set when a scrape during sleep already reported the throughput buckets
    bool           should_reset_buckets = false;
    // call right before sleep to update the cached responses
    void update_cached_responses(bool is_sleeping);
};
