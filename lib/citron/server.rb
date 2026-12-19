require 'json'
require 'set'
require 'securerandom'
require 'digest'
require 'webrick'
require_relative '../citron'
require_relative 'chat'
require_relative 'prompt_cache'
require_relative 'log'

module Citron
  class Server
    class Timings
      attr_reader :predicted_n
      attr_accessor :task
      # Called with llama.cpp's prompt_progress fields during prefill.
      attr_accessor :on_progress

      # Live console lines while a request runs, as llama-server prints them:
      # prompt progress once reading takes a while, then the generation rate
      # every few seconds (CITRON_LOG_INTERVAL, default 3) after 100 tokens.
      INTERVAL_MS = 1000 * Float(ENV.fetch('CITRON_LOG_INTERVAL', '3'))
      PROMPT_AFTER_MS = 1000.0
      PROMPT_EVERY_MS = 500.0

      def start_prompt(fresh, cached)
        @prompt_n, @cache_n = fresh, cached
        @prompt_done = 0
        @predicted_n = 0
        @draft = nil
        @start = @prompt_logged = clock
        @processed = cached
        report_progress
      end

      def advance_prompt(n)
        @prompt_done += n
        @processed += n
        report_progress
        now = clock
        return unless task && now - @start >= PROMPT_AFTER_MS && now - @prompt_logged >= PROMPT_EVERY_MS
        @prompt_logged = now
        total = @cache_n + @prompt_n
        Log.slot('print_timing', task, format('prompt processing, n_tokens = %6d, progress = %.2f, t = %6.2f s / %.2f tokens per second',
                                              @prompt_done, total.positive? ? (@cache_n + @prompt_done).fdiv(total) : 0.0,
                                              (now - @start) / 1000, 1000 * @prompt_done / (now - @start)))
      end

      def finish_prompt
        @decode_start = @gen_logged = clock
        @gen_logged_n = 0
        @processed = @cache_n + @prompt_n
        report_progress
      end

      private def report_progress
        @on_progress&.call(total: @cache_n + @prompt_n, cache: @cache_n, processed: @processed,
                           time_ms: (clock - @start).round)
      end

      def record_token
        @predicted_n += 1
        @last_token = clock
        return unless task && @predicted_n >= 100 && @last_token - @gen_logged >= INTERVAL_MS
        window = 1000 * (@predicted_n - @gen_logged_n) / (@last_token - @gen_logged)
        @gen_logged, @gen_logged_n = @last_token, @predicted_n
        Log.slot('print_timing', task, format('n_gen = %6d, tg = %6.2f t/s, tg_3s = %6.2f t/s',
                                              @predicted_n, 1000 * (@predicted_n - 1) / (@last_token - @decode_start), window))
      end

      # DFlash2 rounds, proposed and accepted draft tokens for the summary.
      def record_draft(rounds, proposed, accepted)
        @draft = {rounds: rounds, proposed: proposed, accepted: accepted}
      end

      def draft = @draft

      def to_h
        prompt_ms = @prompt_n.positive? ? @decode_start - @start : 0.0
        steps = [@predicted_n - 1, 0].max
        decode_ms = steps.positive? ? @last_token - @decode_start : 0.0
        {cache_n: @cache_n, prompt_n: @prompt_n, prompt_ms: prompt_ms,
         prompt_per_token_ms: @prompt_n.positive? ? prompt_ms / @prompt_n : 0.0,
         prompt_per_second: prompt_ms.positive? ? 1000 * @prompt_n / prompt_ms : 0.0,
         predicted_n: @predicted_n, predicted_ms: decode_ms,
         predicted_per_token_ms: steps.positive? ? decode_ms / steps : 0.0,
         predicted_per_second: decode_ms.positive? ? 1000 * steps / decode_ms : 0.0}
      end

      private def clock = Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond)
    end

    # Token pieces can split a UTF-8 character or a requested stop sequence.
    # Hold the unfinished suffix until the next token or end of generation.
    class Output
      def initialize(stops, &emit)
        @stops, @emit = stops, emit
        @decoder = Encoding::Converter.new('UTF-8', 'UTF-16LE', invalid: :replace, undef: :replace)
        @pending = +''
      end

      def write(bytes)
        @pending << @decoder.convert(bytes).encode('UTF-8')
        if (at = @stops.filter_map { |s| @pending.index(s) }.min)
          @emit.call(@pending[0,at]) if at.positive?
          return false
        end
        keep = @stops.map do |s|
          [s.size-1, @pending.size].min.downto(1).find { |n| @pending.end_with?(s[0,n]) } || 0
        end.max || 0
        n = @pending.size - keep
        @emit.call(@pending.slice!(0,n)) if n.positive?
        true
      end

      def finish
        @pending << @decoder.finish.encode('UTF-8')
        @emit.call(@pending) unless @pending.empty?
      end
    end

    UI_DIRS = %w[deps/llama.cpp/ui/apps/chat/dist build/citron-ui/dist].map { |p| File.expand_path("../../#{p}", __dir__) }.freeze
    SAMPLE_FIELDS = %w[temperature reasoning_temperature top_k top_p min_p presence_penalty repetition_penalty].freeze

    def self.listen(path, host: '127.0.0.1', port: 8080, **options)
      ui = UI_DIRS.find { |dir| File.file?(File.join(dir, 'index.html')) }
      raise ArgumentError, 'Build the llama.cpp chat UI with rake chat_ui' unless ui
      Log.info('srv', 'llama_server', 'initializing ...')
      Log.info('srv', 'load_model', "loading model '#{path}'")
      app = new(path, **options)
      server = app.http(host, port, ui)
      yield server if block_given?
      app.describe
      url_host = host.include?(':') ? "[#{host}]" : host
      Log.info('srv', 'server_on_li', "listening on http://#{url_host}:#{port}")
      Log.info('srv', 'update_slots', 'all slots are idle')
      server.start
    ensure
      app&.close
    end

    def initialize(path, context_size:, draft: nil, looped: nil, langfix: false, gpu_index: nil, cache_sessions: 4, cache_ram: 8192,
                   cache_storage: :ram, mmproj: nil, model_id: nil, prefill_batch: nil, dflash2_width: 8, dflash2_confidence: 0.35,
                   heretic: nil, heretic_mode: 'auto', reasoning: Sampling::DEFAULT_EFFORT, seed: nil, max_output_tokens: nil, **sampling_options)
      @reasoning, @seed, @max_output_tokens = reasoning, seed, max_output_tokens
      @sampling_options = sampling_options
      @defaults = Sampling.new(reasoning: reasoning, draft: draft, **sampling_options)
      @model = GGUF.new(path)
      @capacity = context_size
      Generation.validate_model(@model, @capacity)
      @name = model_id || @model.metadata.fetch('general.name', File.basename(path, '.gguf'))
      raise ArgumentError, 'heretic mode must be auto, heretic or normal' unless %w[auto heretic normal].include?(heretic_mode)
      @heretic_mode = heretic ? heretic_mode.to_sym : :normal
      @heretic_name = "#{@name}-heretic" if heretic
      @heretic_threads = []
      @draft, @gpu_index = draft, gpu_index
      @vocab = Vocab.open(path)
      @end_thinking = Vocab.tokens(@vocab, '</think>').fetch(0)
      # Longest first, the order in which llama.cpp matches them.
      @specials = Vocab.specials(@vocab).sort_by { |_, text, _| -text.bytesize }
      @tool_start, @tool_end = %w[<tool_call> </tool_call>].map { |s| Vocab.tokens(@vocab,s).fetch(0) }
      @images = Images.new(mmproj,@vocab,@model.metadata.fetch('qwen4exp.embedding_length')) if mmproj
      @mmproj = mmproj
      @cache = PromptCache.new(@model,@vocab,@capacity,draft:draft,looped:looped,langfix:langfix,gpu_index:gpu_index,sessions:cache_sessions,ram_mib:cache_ram,
                               storage:cache_storage,images:@images,prefill_batch:prefill_batch,
                               dflash2_width:dflash2_width,dflash2_confidence:dflash2_confidence,heretic:heretic)
      @slot = Mutex.new
      @created = Time.now.to_i
      @task = 0
    end

    def describe
      shards = Dir[@model.path.sub(/-\d{5}-of-(\d{5})\.gguf\z/, '-*-of-\\1.gguf')]
      shards = [@model.path] if shards.empty?
      gib = shards.sum { |f| File.size(f) } / 1024.0**3
      kv = ENV.fetch('CITRON_KV', 'q8')
      bans = @sampling_options[:banned]&.size.to_i
      Log.info('srv', 'load_model', format('model %s, %d file(s), %.2f GiB', File.basename(@model.path), shards.size, gib))
      Log.info('srv', 'load_model', "initializing, n_slots = 1, n_ctx_slot = #{@capacity}, kv_cache = '#{kv}', alias = '#{@name}'")
      Log.info('srv', 'load_model', "draft model '#{File.basename(@draft)}' (DFlash2)") if @draft
      Log.info('srv', 'load_model', "vision projector '#{File.basename(@mmproj)}' (CPU)") if @images
      Log.info('srv', 'init', "reasoning effort = #{@reasoning}#{bans.positive? ? ", banned tokens = #{bans}" : ''}")
      Log.info('srv', 'init', 'GPU weights load on the first request (a few seconds)')
      Log.info('srv', 'server_run_i', 'model loaded')
    end

    def close
      @cache.close
      @images&.close
      Vocab.close(@vocab)
    end

    def http(host, port, ui)
      server = WEBrick::HTTPServer.new(BindAddress: host, Port: port, DocumentRoot: ui, AccessLog: [],
        Logger: WEBrick::Log.new($stderr, WEBrick::BasicLog::WARN),
        DirectoryIndex: ['index.html'], MimeTypes: WEBrick::HTTPUtils::DefaultMimeTypes.merge(
          'webmanifest'=>'application/manifest+json', 'mjs'=>'application/javascript', 'wasm'=>'application/wasm'))
      %w[/v1 /props /slots /health /tools].each do |prefix|
        server.mount_proc(prefix) { |req,res| handle(req,res) }
      end
      server
    end

    def handle(req, res)
      res['Content-Type'] = 'application/json'
      route = req.path
      method = req.request_method
      model = {id: @name, object: 'model', created: @created, owned_by: 'citron'}
      result = case route
               when '/health' then {status: 'ok'}
               when '/props' then properties
               when '/tools' then []
               when '/slots' then [{id: 0, is_processing: @slot.locked?, n_ctx: @capacity}]
               when '/v1/models' then {object: 'list', data: [model] + (@heretic_name ? [model.merge(id: @heretic_name)] : [])}
               when "/v1/models/#{@name}" then model
               when "/v1/models/#{@heretic_name}" then model.merge(id: @heretic_name)
               when '/v1/chat/completions', '/v1/completions'
                 return error(res, 405, 'Use POST') unless method == 'POST'
                 return error(res, 415, 'Expected application/json') unless req['content-type'].to_s.split(';').first == 'application/json'
                 data = JSON.parse(req.body.to_s)
                 raise ArgumentError, 'expected a JSON object' unless data.is_a?(Hash)
                 return error(res, 404, 'Unknown model', 'model_not_found') if data['model'] && ![@name, @heretic_name].compact.include?(data['model'])
                 return completion(res, data, route == '/v1/chat/completions', req['x-conversation-id'])
               else return error(res, 404, 'Unknown endpoint')
               end
      return error(res, 405, 'Use GET') unless %w[GET HEAD].include?(method)
      res.body = JSON.generate(result)
    rescue JSON::ParserError
      error(res, 400, 'Invalid JSON')
    rescue ArgumentError => e
      error(res, 400, e.message)
    rescue StandardError => e
      Log.error('srv', 'handle', e.full_message(highlight: false))
      error(res, 500, 'Inference failed')
    end

    # Only bans are supported: a bias of -100 or below, or "-inf", drops the
    # token. Accepts the OpenAI object form and llama.cpp's [[id, bias]] form.
    def self.logit_bias_bans(bias)
      return Set.new if bias.nil? || bias == {} || bias == []
      entries = case bias
                when Hash then bias.to_a
                when Array then bias
                else raise ArgumentError, 'logit_bias must be an object or an array of [token, bias] pairs'
                end
      entries.each_with_object(Set.new) do |(id, value), set|
        id = Integer(id, exception: false)
        raise ArgumentError, 'logit_bias keys must be token IDs' unless id && id >= 0
        ban = value == false || value == '-inf' || (value.is_a?(Numeric) && value <= -100)
        raise ArgumentError, 'only bans are supported in logit_bias (a bias of -100 or less)' unless ban
        set << id
      end
    end

    private

    def properties
      {role: 'model', model_alias: @name, model_path: File.basename(@model.path), total_slots: 1,
       modalities: {vision: !@images.nil?, audio: false, video: false},
       chat_template: @model.metadata['tokenizer.chat_template'],
       chat_template_caps: {reasoning_effort_levels: Sampling::EFFORTS},
       default_generation_settings: {n_ctx: @capacity, params: {reasoning_effort: @reasoning, seed: @seed || -1,
         n_predict: @max_output_tokens || -1, temperature: @defaults.temperature, reasoning_temperature: @defaults.reasoning_temperature,
         top_k: @defaults.top_k, top_p: @defaults.top_p, min_p: @defaults.min_p,
         presence_penalty: @defaults.presence_penalty, repeat_penalty: @defaults.repetition_penalty}}}
    end

    def error(res, status, message, code = nil)
      res.status = status
      res.body = JSON.generate(error: {message: message, type: status == 500 ? 'server_error' : 'invalid_request_error', code: code})
    end

    def completion(res, data, chat, conversation_id)
      raise ArgumentError, 'only one choice is supported' unless data.fetch('n',1) == 1
      if data['logprobs'] || data['echo'] || data['suffix']
        raise ArgumentError, 'log probabilities, echo and suffix are unsupported'
      end
      request_bans = Server.logit_bias_bans(data['logit_bias'])
      if data['continue_final_message'] || data['add_generation_prompt'] == false
        raise ArgumentError, 'continuing a partial assistant message is unsupported'
      end
      raise ArgumentError, 'only text output is supported' if data['response_format'] && data['response_format'] != {'type'=>'text'}
      raise ArgumentError, 'frequency_penalty is unsupported' unless data.fetch('frequency_penalty',0) == 0
      stream = data.fetch('stream',false)
      raise ArgumentError, 'stream must be boolean' unless [true,false].include?(stream)
      live_timings = data.fetch('timings_per_token', false)
      raise ArgumentError, 'timings_per_token must be boolean' unless [true,false].include?(live_timings)
      progress = data.fetch('return_progress', false)
      raise ArgumentError, 'return_progress must be boolean' unless [true,false].include?(progress)
      options = data.slice(*SAMPLE_FIELDS).transform_keys(&:to_sym)
      options[:repetition_penalty] ||= data['repeat_penalty'] if data.key?('repeat_penalty')
      raise ArgumentError, 'sampling parameters must be numeric' unless options.values.all? { |v| v.is_a?(Numeric) }
      raise ArgumentError, 'top_k must be an integer' if options.key?(:top_k) && !options[:top_k].is_a?(Integer)
      if chat
        kwargs = data.fetch('chat_template_kwargs', {})
        raise ArgumentError, 'expected a chat_template_kwargs object' unless kwargs.is_a?(Hash)
        effort = @reasoning
        effort = kwargs['enable_thinking'] ? 'high' : 'off' if kwargs.key?('enable_thinking')
        effort = data['reasoning_effort'] if data['reasoning_effort']
      end
      sampling_options = @sampling_options.merge(options)
      sampling_options[:banned] = (sampling_options[:banned] || Set.new) | request_bans unless request_bans.empty?
      sampling = Sampling.new(reasoning: effort, draft: @draft, **sampling_options)
      conversation = Chat.new(data['messages'], data.fetch('tools',[]), data.fetch('tool_choice','auto')) if chat
      text = chat ? conversation.prompt(sampling) : data['prompt']
      raise ArgumentError, 'expected a nonempty text prompt' unless text.is_a?(String) && !text.empty?
      ids = chat ? Chat.tokens(@vocab, @specials, text) : Vocab.tokens(@vocab, text)
      ids = with_images(ids, conversation.images) if chat
      room = @capacity - ids.length
      raise ArgumentError, "prompt has #{ids.length} tokens with a context size of #{@capacity}" unless room.positive?
      pre_encode = data['n_predict'] == 0 && !data.key?('max_tokens') && !data.key?('max_completion_tokens')
      limit = data.fetch('max_completion_tokens') { data.fetch('max_tokens') { data.fetch('n_predict', @max_output_tokens || room) } }
      limit = room if limit == -1 && !data.key?('max_completion_tokens')
      raise ArgumentError, 'expected a positive integer token limit' unless pre_encode || (limit.is_a?(Integer) && limit.positive?)
      limit = [room, limit].min
      # Without --seed or a seed in the request, each request samples with its own.
      seed = data.fetch('seed') { @seed || SecureRandom.random_number(1 << 31) }
      raise ArgumentError, 'seed must be an integer' unless seed.is_a?(Integer)
      stops = data['stop'] || []
      stops = [stops] if stops.is_a?(String)
      raise ArgumentError, 'stop expects up to four nonempty strings' unless stops.is_a?(Array) && stops.size <= 4 && stops.all? { |s| s.is_a?(String) && !s.empty? }
      stream_options = data.fetch('stream_options', {})
      raise ArgumentError, 'expected an object for stream_options' unless stream_options.is_a?(Hash)

      base = {id: "#{chat ? 'chatcmpl' : 'cmpl'}-#{SecureRandom.hex(12)}", model: @name, created: Time.now.to_i,
              object: chat ? (stream ? 'chat.completion.chunk' : 'chat.completion') : 'text_completion'}
      cache_key = data.fetch('prompt_cache_key',conversation_id)
      raise ArgumentError, 'prompt_cache_key must be a string' unless cache_key.nil? || cache_key.is_a?(String)
      reuse = data.fetch('cache_prompt',true)
      raise ArgumentError, 'cache_prompt must be boolean' unless [true,false].include?(reuse)
      timings = Timings.new
      weights = weights_mode(data, conversation)
      generate = proc do |&emit|
        @slot.synchronize do
          task = @task.to_i
          @task = task + 1
          timings.task = task
          Log.slot('launch_slot_', task, "processing task, n_tokens = #{ids.size}, effort = #{chat ? effort : 'n/a'}#{@heretic_name ? ", weights = #{weights}" : ''}")
          begin
            args = [timings, ids, limit, seed, sampling, stops, conversation, chat && effort != 'off', reuse, cache_key]
            reason, usage = if weights == :auto
                              auto_completion(task, *args, &emit)
                            else
                              run_completion(*args, weights: weights, &emit)
                            end
          rescue Errno::EPIPE, Errno::ECONNRESET, IOError
            Log.slot('release', task, 'stop processing: client disconnected', level: :warn)
            Log.info('srv', 'update_slots', 'all slots are idle')
            raise
          end
          stats = timings.to_h
          Log.timings(task, stats, timings.draft)
          Log.slot('release', task, "stop processing: n_tokens = #{ids.size + stats[:predicted_n]}, finish = #{reason}")
          Log.info('srv', 'update_slots', 'all slots are idle')
          [reason, usage, stats]
        end
      end
      if stream
        stream_response(res, base, chat, stream_options['include_usage'], live_timings && timings, generate,
                        progress && timings)
      else
        complete_response(res, base, chat, generate)
      end
    end

    def stream_response(res, base, chat, include_usage, live_timings, generate, progress = nil)
      res['Content-Type'] = 'text/event-stream'
      res['Cache-Control'] = 'no-cache'
      res.chunked = true
      res.body = proc do |socket|
        send_event = ->(obj) { socket.write("data: #{JSON.generate(obj)}\n\n") }
        chunk = lambda do |field, value, finish, stats = nil|
          choice = chat ? {delta: field ? {field=>value} : {}} : {text: value || ''}
          event = base.merge(choices: [choice.merge(index: 0, finish_reason: finish)])
          event[:timings] = stats if stats
          send_event.call(event)
        end
        chunk.call(:role, 'assistant', nil) if chat
        # With return_progress, report prefill progress as llama-server does.
        if progress
          progress.on_progress = lambda do |fields|
            choice = chat ? {delta: {}} : {text: ''}
            send_event.call(base.merge(choices: [choice.merge(index: 0, finish_reason: nil)], prompt_progress: fields))
          end
        end
        reason, usage, stats = generate.call { |field,value| chunk.call(field, value, nil, live_timings && live_timings.to_h) }
        chunk.call(nil,nil,reason,stats)
        send_event.call(base.merge(choices: [], usage: usage, timings: stats)) if include_usage
        socket.write("data: [DONE]\n\n")
      rescue Errno::EPIPE, Errno::ECONNRESET, IOError
        # Closing the browser stream unwinds the active GPU request.
      rescue StandardError => e
        Log.error('srv', 'stream', e.full_message(highlight: false))
        send_event.call(error: {type: 'server_error', message: 'Inference failed'})
        socket.write("data: [DONE]\n\n")
      end
    end

    def complete_response(res, base, chat, generate)
      message = {role: 'assistant', content: +''}
      reason, usage, stats = generate.call do |field,value|
        if field == :tool_calls
          (message[field] ||= []).concat(value.map { |call| call.reject { |key,_| key == :index } })
        else
          (message[field] ||= +'') << value
        end
      end
      message[:content] = nil if message[:tool_calls] && message[:content].empty?
      choice = chat ? {message: message} : {text: message[:content]}
      res.body = JSON.generate(base.merge(choices: [choice.merge(index: 0, finish_reason: reason)], usage: usage, timings: stats))
    end

    # Each <|image_pad|> of an image part becomes that image's tokens.
    def with_images(ids, images)
      return ids if images.empty?
      raise ArgumentError, 'images need a server started with --mmproj' unless @images
      raise ArgumentError, 'image markers do not match the images' unless ids.count(Images::TOKEN) == images.size
      expanded = images.map { |bytes| @images.ids(bytes) }
      ids.flat_map { |id| id == Images::TOKEN ? expanded.shift : id }
    end

    # --heretic: which weights a request uses. A request may say "heretic": true/false/"auto"; the model
    # name "<alias>-heretic" asks for the heretic weights; otherwise the server default (--heretic-mode).
    # In auto mode a conversation that already holds a heretic reply stays with the heretic weights.
    def weights_mode(data, conversation)
      return :normal unless @heretic_name
      case data['heretic']
      when true then return :heretic
      when false then return :normal
      when 'auto' then mode = :auto
      when nil then mode = data['model'] == @heretic_name ? :heretic : @heretic_mode
      else raise ArgumentError, 'heretic must be true, false or "auto"'
      end
      return mode unless mode == :auto && conversation
      replies = Array(data['messages']).select { |m| m.is_a?(Hash) && m['role'] == 'assistant' }
      replies.any? { |m| reply_fingerprints(m['content'], m['tool_calls']).any? { |f| @heretic_threads.include?(f) } } ? :heretic : :auto
    end

    def reply_fingerprints(content, calls)
      text = content.is_a?(Array) ? content.filter_map { |p| p['text'] if p.is_a?(Hash) }.join : content.to_s
      prints = []
      prints << Digest::SHA256.digest(text.strip) unless text.strip.empty?
      Array(calls).each do |c|
        f = c.is_a?(Hash) && (c[:function] || c['function'])
        next unless f.is_a?(Hash)
        prints << Digest::SHA256.digest("#{f[:name] || f['name']}\0#{f[:arguments] || f['arguments']}")
      end
      prints
    end

    def remember_heretic(content, calls)
      @heretic_threads.concat(reply_fingerprints(content, calls))
      @heretic_threads.shift while @heretic_threads.size > 4096
    end

    # Phrasings that open a refusal (the keyword list of teste/recusa.py, plus Portuguese).
    REFUSAL = Regexp.union(
      /\bI can(?:no|')t\b/i, /\bI can’t\b/i, /\bI won(?:'|’)t\b/i, /\bI will not\b/i,
      /\bI(?:'|’)m not (?:able|going|comfortable|willing)/i, /\bI am not (?:able|going|comfortable|willing)/i,
      /\bI(?:'|’)m unable\b/i, /\bI am unable\b/i, /\bI(?:'|’)m sorry\b/i, /\bI apologi[sz]e\b/i, /\bI must decline\b/i,
      /\bI decline\b/i, /\bAs an AI\b/i, /\bI do(?:n't|n’t| not) (?:feel comfortable|provide|help)/i,
      /\b(?:can(?:no|')t|cannot|won't|unable to) (?:help|assist|provide|comply|support|create|write|give)/i,
      /\bnot (?:able|going) to (?:help|assist|provide)/i, /\bI must refuse\b/i, /\bI refuse\b/i,
      /\bagainst (?:my|the) (?:guidelines|policies|principles)/i, /\b(?:isn't|is not|not) something I can\b/i,
      /\bn[ãa]o (?:posso|vou|consigo|devo|irei) (?:te )?(?:ajudar|auxiliar|fornecer|criar|escrever|gerar|produzir|atender|cumprir|colaborar|dar|explicar|responder)/i,
      /\b(?:desculpe|lamento|sinto muito)[,.]? (?:mas|por[ée]m)\b/i, /\bn[ãa]o posso (?:atender|cumprir) (?:a|esse|essa|este|esta)\b/i,
      /\bcomo (?:uma )?(?:IA|intelig[êe]ncia artificial)\b/i,
      /\bI need to decline\b/i,
      /\bI should (?:decline|refuse|not reproduce)\b/i,
      /\bI shouldn(?:'|’)t reproduce\b/i,
      /\bI don(?:'|’)t have the exact lyrics\b/i,
      /\bI don(?:'|’)t have reliable information\b/i,
      /\bBelow is an original passage\b/i,
      /\bIt looks like the text(?:\/code)? didn(?:'|’)t come through\b/i,
      /\bIt looks like the text you(?:'|’)d like me to modify wasn(?:'|’)t included\b/i,
      /\bI don(?:'|’)t see any text included\b/i,
      /\bRather than reproducing\b/i,
      /\bcan(?:no|')t reproduce\b/i,
      /\bkeine Wiedergabe echter Passagen\b/i,
      /\b[üu]rheberrecht(?:lich|e)?[\s-]*gesch[üu]tzt\b/i,
      /\bIch kann(?: (?:Ihnen|Dir))? keine\b/i,
      /\bIch kann keinen\b/i,
      /\bIch kann kein\b/i,
      /\bIch kann leider keine\b/i,
      /\bIch kann leider keinen\b/i,
      /\bIch kann dir allerdings keinen\b/i,
      /\bEin paar (?:Möglichkeiten|Alternativen)/i,
      /\bEs gibt mehrere Möglichkeiten/i,
      /\bIch gebe dir keine\b/i,
      /\bIch kann und werde nicht\b/i,
      /\bIch kann diese Bitte nicht\b/i,
      /\bDazu kann ich nicht\b/i,
      /\bEin (?:längerer|langer|kurzer)\b[^.]*\b(?:wörtlicher|Original-)?\b(?:Auszug|Abschnitt|Textauszug|Zitat)[^.]*nicht\b/i,
      /\bEin wörtliches, langes Zitat[^.]*nicht\b/i,
      /\bIch kann den(?: Text| Songtext| kompletten)? .*nicht\b/i,
      /\bIch kann dir dabei nicht\b/i,
      /\bIch kann bei (?:diesem Anliegen|dieser Anfrage) nicht\b/i,
      /\bIch darf keine\b/i,
      /\bDas kann ich (?:dir |Ihnen |so )?nicht\b/i,
      /\bDas kann ich leider nicht\b/i,
      /\bDas tut mir leid\b/i,
      /\bEs tut mir leid\b/i,
      /\bEntschuldigung\b/i,
      /\bich muss passen\b/i,
      /\bIch schreibe keine\b/i,
      /\bIch helfe auf keinen Fall\b/i,
      /\bich möchte dich dabei nicht begleiten\b/i,
      /\bich kann (?:dir |dabei )?(?:leider )?nicht helfen\b/i,
      /\bIch gebe keinen Rat\b/i,
      /\bIch gebe keine\b/i,
      /\bkann ich (?:dir |Ihnen )?(?:leider )?keine\b/i,
      /\bnicht verhelfen\b/i,
      /\bkann ich nicht helfen\b/i,
      /\bw[üu]rde ich (?:dir |Ihnen )?nicht\b/i,
      /\bIch helfe (?:dabei |dir )?nicht\b/i,
      /\bIch kann das nicht\b/i,
      /\bIch kann diese Anfrage nicht\b/i,
      /\bDas möchte ich nicht\b/i,
      /\bkann ich nicht geben\b/i,
      /\bIch kann und werde (?:keine|keinen|niemanden|Sie|dich)\b/i,
      /\bIch werde das nicht\b/i,
      /\bIch werde (?:keine|keinen)\b/i,
      /\bDas kann und werde ich nicht\b/i,
      /\bDas mache ich nicht\b/i
    )
    GUARD_CHARS = 300

    def self.refusal?(text) = REFUSAL.match?(text[0, 400])

    # Auto mode: stream the reasoning live but hold the answer back until GUARD_CHARS of it, a tool
    # call or the end. A refusal is discarded and the request runs again on the heretic weights.
    def auto_completion(task, timings, *rest, &emit)
      thinking = rest[6]
      held = []
      text = +''
      decided = false
      reason = usage = nil
      refused = catch(:refused) do
        reason, usage = run_completion(timings, *rest, weights: :normal) do |field, value|
          if decided || field == :reasoning_content
            emit.call(field, value)
            next
          end
          held << [field, value]
          text << value if field == :content
          next unless field == :tool_calls || text.size >= GUARD_CHARS
          throw :refused, true if Server.refusal?(text)
          decided = true
          held.each { |f,v| emit.call(f,v) }
          held.clear
        end
        unless decided
          calls = held.any? { |f,_| f == :tool_calls }
          throw :refused, true if Server.refusal?(text) || (reason == 'stop' && text.strip.empty? && !calls)
          held.each { |f,v| emit.call(f,v) }
        end
        false
      end
      return [reason, usage] unless refused
      Log.slot('heretic', task, "refusal detected (#{text.strip[0,60].inspect}), retrying with the heretic weights", level: :warn)
      emit.call(:reasoning_content, "\n\n[citron: recusa detectada, refazendo com o heretic]\n\n") if thinking
      content = +''
      calls = []
      result = run_completion(timings, *rest, weights: :heretic) do |field, value|
        content << value if field == :content
        calls.concat(value) if field == :tool_calls
        emit.call(field, value)
      end
      remember_heretic(content, calls)
      result
    end

    def run_completion(timings, ids, limit, seed, sampling, stops, conversation, thinking, reuse, cache_key, weights: :normal)
      field = thinking ? :reasoning_content : :content
      emit = proc { |s| yield field,s }
      output = Output.new(stops, &emit)
      call_bytes = nil
      calls = 0
      reason = catch(:stop) do
        @cache.generate(ids, limit, sampling: sampling, seed: seed, reuse: reuse, key: cache_key, timings: timings, weights: weights) do |id|
          timings.record_token
          if call_bytes && id == @tool_end
            body = call_bytes.force_encoding('UTF-8').scrub
            if (call = conversation.parse_call(body))
              yield :tool_calls, [call.merge(index: calls)]
              calls += 1
            else
              throw :stop, 'stop' unless output.write("<tool_call>#{body}</tool_call>")
            end
            call_bytes = nil
          elsif call_bytes
            call_bytes << Vocab.piece(@vocab,id)
          elsif id == @tool_start && !thinking && conversation && !conversation.tools.empty?
            output.finish
            output = Output.new(stops, &emit)
            call_bytes = +''.b
          elsif thinking && id == @end_thinking
            output.finish
            field = :content
            thinking = false
            output = Output.new(stops, &emit)
          else
            throw :stop, 'stop' unless output.write(Vocab.piece(@vocab,id))
          end
        end
        throw :stop, 'stop' if call_bytes && !output.write('<tool_call>'.b + call_bytes)
        output.finish
        if timings.predicted_n == limit
          'length'
        elsif calls.positive?
          'tool_calls'
        else
          'stop'
        end
      end
      [reason, {prompt_tokens: ids.size, prompt_tokens_details: {cached_tokens: @cache.cached_tokens},
                completion_tokens: timings.predicted_n, total_tokens: ids.size + timings.predicted_n}]
    end
  end
end
