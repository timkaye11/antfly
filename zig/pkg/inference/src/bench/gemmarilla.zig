// Copyright 2026 Antfly, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Offline inference. One or more groups of [question; documents] in F32.
//! With a Gemma decoder and a framed prompt, emit greedy token IDs instead.
const std = @import("std");
const internal = @import("inference_internal");
const api = internal.server.gemmarilla_service;
const Serving = union(enum) { single, jsonl, scale, http: u16 };
const copy = internal.pipelines.gemmarilla_span;
const module = internal.pipelines.gemmarilla;
const native = internal.native_compute.native;
const file = internal.util.c_file;
const a = std.heap.c_allocator;

pub fn main(init: std.process.Init) !void {
    var args = std.process.Args.Iterator.init(init.minimal.args);
    _ = args.next();
    var weights = args.next() orelse return error.MissingWeights;
    var cuda = false;
    var serve: Serving = .single;
    while (true) {
        if (std.mem.eql(u8, weights, "--cuda")) {
            cuda = true;
        } else if (std.mem.eql(u8, weights, "--serve")) {
            if (serve != .single) return error.InvalidArgument;
            serve = .jsonl;
        } else if (std.mem.eql(u8, weights, "--scale")) {
            if (serve != .single) return error.InvalidArgument;
            serve = .scale;
        } else if (std.mem.eql(u8, weights, "--http")) {
            if (serve != .single) return error.InvalidArgument;
            const port = try std.fmt.parseInt(u16, args.next() orelse return error.MissingPort, 10);
            if (port == 0) return error.InvalidArgument;
            serve = .{ .http = port };
        } else break;
        weights = args.next() orelse return error.MissingWeights;
    }
    const input = args.next() orelse return error.MissingVectors;
    const option = args.next();
    if (std.mem.eql(u8, weights, "--rag")) {
        const prompts = option orelse return error.MissingPromptFile;
        const task = args.next() orelse return error.MissingTask;
        if (!std.mem.eql(u8, task, "triviaqa")) return error.UnsupportedRagTask;
        return runDecoder(init.io, input, prompts, task, null, null, .learned, cuda, serve, &args);
    }
    if (std.mem.eql(u8, weights, "--extract-verified")) {
        const head = option orelse return error.MissingSpanHead;
        return run(init.io, input, head, .verified, null, cuda, serve, &args);
    }
    const lengths = if (option) |flag| std.mem.eql(u8, flag, "--counts") else false;
    const policy: copy.Policy = if (std.mem.eql(u8, input, "--ask-required")) .required else if (std.mem.eql(u8, input, "--ask-gain")) .gain else if (std.mem.eql(u8, input, "--ask-window")) .always else .learned;
    const hybrid = policy != .learned or std.mem.eql(u8, input, "--ask-copy");
    const ask = hybrid or std.mem.eql(u8, input, "--ask");
    const generate = if (option) |flag| std.mem.eql(u8, flag, "--decode") else false;
    if (!ask and option != null and !lengths and !generate) return error.InvalidArgument;
    var store = native.WeightStore{ .allocator = a, .resident_weights = .empty, .lazy_weights = .empty };
    defer store.deinitOwned();
    const reader = blk: {
        const buf = try file.readFileMax(a, weights, 400 * 1024 * 1024);
        defer a.free(buf);
        break :blk try module.load(a, buf, module.NativeSink{ .store = &store });
    };
    const Cuda = if (@hasDecl(internal.native_compute.cuda, "CudaCompute")) internal.native_compute.cuda.CudaCompute else void;
    var gpu: Cuda = undefined;
    if (cuda) {
        if (comptime Cuda == void) return error.CudaNotEnabled;
        gpu = try Cuda.init(a);
    }
    defer if (cuda) if (comptime Cuda != void) gpu.deinit();
    var compute = native.NativeCompute.initWithIo(a, &store, null, init.io);
    defer compute.deinit();
    const cb = if (cuda) blk: {
        if (comptime Cuda == void) return error.CudaNotEnabled;
        gpu.strict_f32_weights = true;
        try gpu.resident_weights.ensureUnusedCapacity(a, store.resident_weights.count());
        var it = store.resident_weights.iterator();
        while (it.next()) |entry| {
            const key = try a.dupe(u8, entry.key_ptr.*);
            errdefer a.free(key);
            try gpu.insertWeightFromLoaded(key, entry.value_ptr);
        }
        break :blk gpu.computeBackend();
    } else compute.computeBackend();
    if (ask) {
        const encoder = option orelse return error.MissingEncoder;
        const head = if (hybrid) args.next() orelse return error.MissingSpanHead else null;
        if (reader == .qwen) return error.ExpectedGemmarilla;
        if (policy == .gain and reader != .general) return error.GainRequiresGeneralReader;
        const decoder = args.next() orelse return error.MissingDecoder;
        const prompts = args.next() orelse return error.MissingPromptFile;
        const task = args.next() orelse return error.MissingTask;
        return runDecoder(init.io, decoder, prompts, task, .{ .path = encoder, .reader = reader, .cb = &cb }, head, policy, cuda, serve, &args);
    }
    if (serve != .single) return error.InvalidArgument;
    const d = reader.config().embedding_dim;
    const data = try file.readFileMax(a, input, 512 * 1024 * 1024);
    defer a.free(data);
    if (data.len == 0 or data.len % (d * 4) != 0) return error.BadRowSize;
    const rows = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(data)));
    var counts = std.ArrayList(usize).empty;
    defer counts.deinit(a);
    if (lengths) {
        while (args.next()) |count| try counts.append(a, try std.fmt.parseInt(usize, count, 10));
    } else try counts.append(a, rows.len / d - 1);
    var total: usize = 0;
    for (counts.items) |count| {
        if (count == 0 or count > 4096) return error.BadDocumentCount;
        total = try std.math.add(usize, total, count + 1);
    }
    if (total != rows.len / d) return error.BadDocumentCount;
    const stdout = std.Io.File.stdout();
    var start: usize = 0;
    for (counts.items) |count| {
        const end = start + (count + 1) * d;
        const memory = try reader.read(&cb, a, rows[start + d .. end], rows[start..][0..d]);
        defer a.free(memory);
        start = end;
        if (generate) {
            if (reader == .qwen) return error.ExpectedGemmarilla;
            const decoder = args.next() orelse return error.MissingDecoder;
            const prompt = args.next() orelse return error.MissingPrompt;
            const limit = try std.fmt.parseInt(usize, args.next() orelse return error.MissingTokenLimit, 10);
            if (args.next() != null or limit == 0 or limit > 512) return error.InvalidArgument;
            const bytes = try file.readFileMax(a, prompt, 128 * 1024);
            defer a.free(bytes);
            var parsed = try std.json.parseFromSlice([]const i64, a, bytes, .{});
            defer parsed.deinit();
            var dec = try Backend.init(decoder, cuda);
            defer dec.deinit();
            const ids = try decode(&dec, parsed.value, memory, limit, null);
            defer a.free(ids);
            const json = try std.json.Stringify.valueAlloc(a, ids, .{});
            defer a.free(json);
            try stdout.writeStreamingAll(init.io, json);
            try stdout.writeStreamingAll(init.io, "\n");
        } else try stdout.writeStreamingAll(init.io, std.mem.sliceAsBytes(memory));
    }
}

const Soft = struct { path: []const u8, reader: module.Reader, cb: *const internal.ops.ComputeBackend };
fn runDecoder(io: std.Io, decoder: []const u8, prompts: []const u8, task: []const u8, soft: ?Soft, head: ?[]const u8, policy: copy.Policy, cuda: bool, serve: Serving, args: *std.process.Args.Iterator) !void {
    const json = try file.readFileMax(a, prompts, 64 * 1024);
    defer a.free(json);
    var parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidPrompts;
    var selected = try std.json.parseFromValue(Prompt, a, parsed.value.object.get(task) orelse return error.UnknownTask, .{});
    defer selected.deinit();
    const prompt = selected.value;
    if (prompt.max_new_tokens == 0 or prompt.max_new_tokens > 512 or prompt.max_length > 8192) return error.InvalidPrompts;
    const hf = try internal.server.model_manager.loadHuggingFaceTokenizerFromDir(a, decoder);
    const tok = hf.tokenizer();
    defer tok.deinitTokenizer();
    var dec = try Backend.init(decoder, cuda);
    defer dec.deinit();
    const qa = QA{ .soft = soft, .dec = &dec, .tok = tok, .prompt = prompt };
    if (soft) |memory| return run(io, memory.path, head, policy, qa, cuda, serve, args);
    return dispatch(.{ .io = io, .qa = qa, .policy = policy, .loaded = null }, serve, args);
}

const factory = internal.architectures.session_factory;
const Backend = struct {
    session: internal.backends.Session,
    cb: internal.ops.ComputeBackend,

    fn init(path: []const u8, cuda: bool) !Backend {
        var session = if (cuda) try factory.createCudaSession(a, path) else try factory.createNativeSession(a, path);
        errdefer session.close();
        const cb = try factory.getComputeBackend(session, a);
        errdefer cb.deinit();
        if (cuda and cb.kind() != .cuda) return error.ExpectedCudaBackend;
        return .{ .session = session, .cb = cb };
    }

    fn deinit(self: *Backend) void {
        self.cb.deinit();
        self.session.close();
    }
};

const Timing = struct {
    io: std.Io,
    start: std.Io.Timestamp,
    first_us: i64 = 0,
    block: usize,
    mode: TrialMode,
    inspected: usize = 0,
    passes: [3]Pass = undefined,
    pass_count: usize = 0,

    const Pass = struct { document: usize, margin: f64 };

    fn note(self: *Timing, ev: copy.Evidence, count: usize) void {
        self.passes[self.pass_count] = .{ .document = ev.document, .margin = ev.margin };
        self.pass_count += 1;
        self.inspected += count;
    }

    fn elapsed(self: Timing) i64 {
        return @intCast(@divTrunc(self.start.durationTo(std.Io.Timestamp.now(self.io, .awake)).nanoseconds, 1000));
    }
};
fn decode(dec: *Backend, ids: []const i64, memory: ?[]const f32, limit: usize, timing: ?*Timing) ![]i64 {
    const gen = internal.pipelines.generation;
    const kv = internal.runtime.kv;
    const gpt = internal.architectures.gpt;
    const cfg = factory.getGptConfig(dec.session) orelse return error.NotGptModel;
    if (ids.len + limit > cfg.max_position_embeddings) return error.PromptTooLong;
    const cb = dec.cb;
    var manager = kv.manager.KvManager.init(a);
    defer manager.deinit();
    const kind: kv.pool.BackendKind = if (cb.kind() == .cuda) .cuda else .native;
    const spec = internal.execution.decoder_storage.requestMetadataPool(internal.execution.decoder_storage.poolPlan(kind, factory.recommendedKvDTypeForSession(dec.session, kind), &cfg, .{}));
    const pool = try manager.addPool(spec);
    var storage = try kv.storage_runtime.KvStorageRuntime.init(a, spec);
    defer storage.deinit();
    if (kind == .cuda) try cb.provisionKvDeviceWriteHook(&storage);
    var state = gen.NativeDecodeState.initPaged(a, &manager, pool, null);
    state.kv_storage = &storage;
    state.configureForGptConfig(cfg);
    defer state.deinit();
    // Long text prompts use bounded prefill blocks and one continuous KV
    // sequence. All soft prompts are still injected in one pass.
    const block = if (timing != null and memory == null) timing.?.block else ids.len;
    var offset: usize = 0;
    while (ids.len - offset > block) : (offset += block) {
        try state.appendPrefillChunk(block);
        const partial = state.gptDecodeContext(offset + block, block);
        if (partial.attention_mode != .paged_prefill) return error.ExpectedPagedPrefill;
        try gpt.forwardHiddenOnly(&cb, a, cfg, ids[offset..][0..block], 1, offset + block, &partial);
    }
    const tail = ids[offset..];
    if (offset == 0) try state.notePrefill(ids.len) else try state.appendPrefillChunk(tail.len);
    const ctx = state.gptDecodeContext(ids.len, tail.len);
    var logits = if (memory) |rows| try module.prefill(&cb, a, cfg, ids, rows, &ctx) else blk: {
        // Ordinary RAG passes all retrieved text as Gemma token IDs. Project
        // only the last prefill row, exactly as in the soft-memory path.
        const weights = try gpt.getEmbeddingWeight(&cb, cfg);
        defer cb.free(weights);
        const hidden = try gpt.lookupScaledTokenEmbeddings(&cb, a, cfg, weights, tail, tail.len, cfg.hidden_size);
        const ple = gpt.computePleVectors(&cb, a, cfg, tail, hidden, tail.len) catch |err| {
            cb.free(hidden);
            return err;
        };
        defer if (ple) |v| cb.free(v);
        break :blk try gpt.forwardLastLogitsLastRowFromEmbeddingsWithLayer0Overrides(&cb, a, cfg, hidden, .{}, 1, ids.len, &ctx, ple);
    };
    defer a.free(logits);
    var tokens = std.ArrayList(i64).empty;
    errdefer tokens.deinit(a);
    while (true) {
        for (logits) |value| if (!std.math.isFinite(value)) return error.InvalidLogits;
        const id: i64 = @intCast(std.mem.findMax(f32, logits));
        if (tokens.items.len == 0) {
            if (timing) |t| t.first_us = t.elapsed();
        }
        try tokens.append(a, id);
        if (id == 1 or id == 50 or id == 106 or tokens.items.len == limit) break;
        try state.appendGeneratedToken();
        const total = ids.len + tokens.items.len;
        const context = state.gptDecodeContext(total, 1);
        const next = try gpt.forward(&cb, a, cfg, &.{id}, 1, total, &context);
        a.free(logits);
        logits = next;
    }
    return tokens.toOwnedSlice(a);
}

const Prompt = struct { system: []const u8, suffix: []const u8, max_new_tokens: usize, max_length: usize };
const QA = struct {
    soft: ?Soft,
    tok: internal.tokenizer.Tokenizer,
    prompt: Prompt,
    dec: *Backend,
};
const Request = api.Request;
const Result = struct {
    answer: []const u8,
    reader: ?[]const u8 = null,
    prompt_ids: ?[]const i64 = null,
    generated_ids: ?[]const i64 = null,
    evidence: ?copy.Evidence,
};
const Processor = internal.tokenizer.sentencepiece.Processor;

fn run(io: std.Io, encoder: []const u8, head: ?[]const u8, policy: copy.Policy, qa: ?QA, cuda: bool, serve: Serving, args: *std.process.Args.Iterator) !void {
    const sp_path = try std.fs.path.join(a, &.{ encoder, "tokenizer.model" });
    defer a.free(sp_path);
    var sp = try internal.tokenizer.sentencepiece.Processor.initFromPath(a, sp_path);
    defer sp.deinit();
    const info = sp.modelInfo();
    if (info.bos_id != 2 or info.eos_id != 1 or info.vocabulary_size != 262144) return error.WrongEncoderTokenizer;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var loaded = if (head) |path| try copy.Loaded.load(arena.allocator(), path, policy) else null;
    var enc = try Backend.init(encoder, cuda);
    defer enc.deinit();
    defer if (loaded) |*h| h.deinit();
    if (loaded) |*h| try h.prepare(a, &enc.cb);
    if (factory.getEmbeddingGemma2Config(enc.session) == null) return error.ExpectedEmbeddingGemma2;
    const runner = Runner{ .io = io, .sp = &sp, .enc = &enc, .loaded = if (loaded) |*h| h else null, .qa = qa, .policy = policy };
    return dispatch(runner, serve, args);
}

fn dispatch(runner: Runner, serve: Serving, args: *std.process.Args.Iterator) !void {
    const io = runner.io;
    if (serve == .single) {
        const question = args.next() orelse return error.MissingQuestion;
        var docs = std.ArrayList([]const u8).empty;
        defer docs.deinit(a);
        while (args.next()) |doc| try docs.append(a, doc);
        return runner.answer(.{ .question = question, .documents = docs.items });
    }
    if (args.next() != null) return error.InvalidArgument;
    if (serve == .scale) return scale(runner);
    if (serve == .http) {
        var service = api.Service{ .context = &runner, .infer = Runner.httpAnswer };
        return service.listen(a, io, serve.http);
    }
    const buf = try a.alloc(u8, 4 * 1024 * 1024);
    defer a.free(buf);
    var stdin = std.Io.File.stdin().readerStreaming(io, buf);
    while (try stdin.interface.takeDelimiter('\n')) |line| {
        runner.handle(line) catch |err| {
            if (err == error.WriteFailed) return err;
            const msg = try std.json.Stringify.valueAlloc(a, .{ .@"error" = @errorName(err) }, .{});
            defer a.free(msg);
            try writeLine(io, msg);
        };
    }
}

fn writeLine(io: std.Io, output: []const u8) !void {
    try std.Io.File.stdout().writeStreamingAll(io, output);
    try std.Io.File.stdout().writeStreamingAll(io, "\n");
}

fn encode(sp: *Processor, enc: *Backend, texts: []const []const u8) ![]f32 {
    const cfg = factory.getEmbeddingGemma2Config(enc.session).?;
    const cb = enc.cb;
    const rows = try a.alloc(f32, 768 * texts.len);
    errdefer a.free(rows);
    for (texts, 0..) |text, index| {
        const prefix = if (index == 0) "task: search result | query: " else "title: none | text: ";
        const rendered = try std.mem.concat(a, u8, &.{ prefix, text });
        defer a.free(rendered);
        var tokens = try sp.tokenizer().encodeForModel(a, rendered, 8193);
        defer tokens.deinit();
        const n = std.mem.indexOfScalar(i32, tokens.attention_mask, 0) orelse return error.EmbeddingInputTooLong;
        const ids = try a.alloc(i64, n);
        defer a.free(ids);
        for (ids, tokens.ids[0..n]) |*dst, id| dst.* = id;
        const mask = try a.alloc(i64, n);
        defer a.free(mask);
        @memset(mask, 1);
        const vector = if (cb.kind() == .cuda) blk: {
            if (comptime !@hasDecl(internal.native_compute.cuda, "CudaCompute")) return error.CudaNotEnabled;
            const gpu: *internal.native_compute.cuda.CudaCompute = @ptrCast(@alignCast(cb.ptr));
            break :blk try gpu.runEmbeddingGemma2(a, cfg.resident orelse return error.UnsupportedEmbeddingGemma2Backend, .{ .token_ids = ids }, mask, 1, ids.len, 768, cb.execution_control);
        } else try internal.pipelines.embedding_gemma2.preparedText(&cb, a, cfg, ids, mask, 768);
        defer a.free(vector);
        for (rows[index * 768 ..][0..768], vector) |*dst, v| dst.* = @floatCast(@as(f16, @floatCast(v)));
    }
    return rows;
}

const Runner = struct {
    io: std.Io,
    sp: ?*Processor = null,
    enc: ?*Backend = null,
    loaded: ?*const copy.Loaded,
    window_ranker: ?*const copy.WindowRanker = null,
    qa: ?QA,
    policy: copy.Policy,

    fn handle(self: Runner, line: []const u8) !void {
        var parsed = try std.json.parseFromSlice(Request, a, line, .{});
        defer parsed.deinit();
        try self.answer(parsed.value);
    }

    fn answer(self: Runner, request: Request) !void {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const tmp = arena.allocator();
        const result = try self.infer(tmp, request);
        try writeLine(self.io, try std.json.Stringify.valueAlloc(tmp, result, .{ .emit_null_optional_fields = false }));
    }

    fn httpAnswer(raw: *const anyopaque, tmp: std.mem.Allocator, request: Request) !api.Reply {
        const self: *const Runner = @ptrCast(@alignCast(raw));
        // HTTP workers need the device's primary context on their own thread.
        const cb = if (self.enc) |enc| enc.cb else self.qa.?.dec.cb;
        if (cb.kind() == .cuda) {
            if (comptime !@hasDecl(internal.native_compute.cuda, "CudaCompute")) return error.CudaNotEnabled;
            const gpu: *internal.native_compute.cuda.CudaCompute = @ptrCast(@alignCast(cb.ptr));
            try gpu.ctx.makeCurrent();
        }
        return .{ .answer = (try self.infer(tmp, request)).answer };
    }

    fn infer(self: Runner, tmp: std.mem.Allocator, request: Request) !Result {
        return self.answerFromMemory(tmp, request, null, null);
    }

    fn answerFromMemory(self: Runner, tmp: std.mem.Allocator, request: Request, cached: ?[]const f32, timing: ?*Timing) !Result {
        const io = self.io;
        const policy = self.policy;
        const question = std.mem.trim(u8, request.question, " \r\n\t");
        if (question.len == 0 or std.mem.indexOf(u8, question, "<|") != null or std.mem.indexOf(u8, question, "|>") != null) return error.InvalidQuestion;
        if (request.documents.len == 0) return error.MissingDocument;
        if (request.documents.len > 4096) return error.InvalidMemorillaInput;
        for (request.documents) |doc| if (doc.len == 0) return error.InvalidMemorillaInput;
        const texts = try std.mem.concat(tmp, []const u8, &.{ &.{question}, request.documents });
        const fresh = if (self.enc != null and cached == null) try encode(self.sp.?, self.enc.?, texts) else null;
        defer if (fresh) |v| a.free(v);
        const vectors: ?[]const f32 = cached orelse fresh;
        const evidence = if (self.loaded) |h| blk: {
            const cfg = factory.getEmbeddingGemma2Config(self.enc.?.session).?;
            if (timing) |t| {
                if (t.mode == .window) {
                    const ranker = self.window_ranker orelse return error.MissingWindowModel;
                    const ev = try copy.selectWithRanker(tmp, io, h, self.sp.?, &self.enc.?.cb, cfg, texts, vectors.?, ranker);
                    t.note(ev, 2);
                    break :blk ev;
                }
                if (t.mode == .top5 or t.mode == .adaptive) {
                    break :blk try self.searchRanked(tmp, texts, vectors.?, t);
                }
            }
            const ev = try copy.select(tmp, io, h, self.sp.?, &self.enc.?.cb, cfg, texts, vectors.?);
            if (timing) |t| t.note(ev, @min(2, request.documents.len));
            break :blk ev;
        } else null;
        const qa = self.qa orelse {
            const ev = evidence.?;
            return .{ .answer = if (ev.open) ev.span_text else "UNKNOWN", .evidence = ev };
        };
        const reader = if (qa.soft) |soft| @tagName(soft.reader) else "rag";
        const tok = qa.tok;
        const prompt = qa.prompt;
        if (policy == .required and !evidence.?.open) {
            return .{ .reader = reader, .prompt_ids = &.{}, .generated_ids = &.{}, .answer = "UNKNOWN", .evidence = evidence };
        }
        const markers: [16][9]u8 = @splat("<|image|>".*);
        const system = try std.mem.concat(tmp, u8, &.{
            "<bos><|turn>system\n", prompt.system, "\nMemory", std.mem.asBytes(&markers), "Memory<turn|>\n<|turn>user\n",
        });
        const user = try std.mem.concat(tmp, u8, &.{ question, prompt.suffix, "<turn|>\n<|turn>model\n" });
        // Keep the sampled IDs verbatim, including their per-layer identities.
        // A closed gate follows precisely the original soft prompt path.
        const encoded = if (qa.soft == null) blk: {
            for (request.documents) |doc| {
                if (std.mem.indexOf(u8, doc, "<|") != null or std.mem.indexOf(u8, doc, "|>") != null) return error.InvalidMemorillaInput;
            }
            const context = try std.mem.join(tmp, "\n\n", request.documents);
            const framed = try std.mem.concat(tmp, u8, &.{
                "<bos><|turn>system\nYou are a helpful assistant.<turn|>\n<|turn>user\n", context, "\n\n", user,
            });
            break :blk try tok.encode(tmp, framed);
        } else if (evidence != null and evidence.?.open) blk: {
            const record = evidence.?;
            // An excerpt is a continuation inside the user turn. Whole-string
            // decoding strips the first metaspace, which would reject an exact
            // match whenever the window starts with a word boundary.
            var literal: std.ArrayList(u8) = .empty;
            for (record.window_ids) |id| try literal.appendSlice(tmp, try tok.decodeToken(tmp, id, false));
            if (!std.mem.eql(u8, literal.items, record.window_text)) return error.EvidenceTokenizerMismatch;
            const left = try tok.encode(tmp, try std.mem.concat(tmp, u8, &.{ system, "Source excerpt:\n" }));
            const right = try tok.encode(tmp, try std.mem.concat(tmp, u8, &.{ "\n\n", user }));
            break :blk try std.mem.concat(tmp, i32, &.{ left, record.window_ids, right });
        } else try tok.encode(tmp, try std.mem.concat(tmp, u8, &.{ system, user }));
        const max_prompt: usize = if (timing != null and qa.soft == null) 16384 else prompt.max_length;
        if (encoded.len > max_prompt) return error.PromptTooLong;
        const ids = try tmp.alloc(i64, encoded.len);
        for (ids, encoded) |*dst, id| dst.* = id;
        const memory = if (qa.soft) |soft| try soft.reader.read(soft.cb, a, vectors.?[768..], vectors.?[0..768]) else null;
        defer if (memory) |m| a.free(m);
        const generated = try decode(qa.dec, ids, memory, prompt.max_new_tokens, timing);
        defer a.free(generated);
        var answer_ids: [512]i32 = undefined;
        var n: usize = 0;
        for (generated) |id| {
            if (id == 1 or id == 50 or id == 106) break;
            answer_ids[n] = @intCast(id);
            n += 1;
        }
        const result = try tok.decodeText(tmp, answer_ids[0..n]);
        const trimmed = std.mem.trim(u8, result, " \t\r\n");
        const reject = policy == .required and !copy.supported(evidence.?.window_text, trimmed);
        return .{ .reader = reader, .prompt_ids = ids, .generated_ids = try tmp.dupe(i64, generated), .answer = if (reject) "UNKNOWN" else trimmed, .evidence = evidence };
    }

    // Benchmark only. The trained head has two document embeddings. Keep
    // that layout and compare span-minus-null margins across disjoint groups.
    // Only the copy stage sees a subset. The reader uses the full ranking.
    fn searchRanked(self: Runner, tmp: std.mem.Allocator, texts: []const []const u8, vectors: []const f32, t: *Timing) !copy.Evidence {
        if (texts.len < 6) return error.BadDocumentCount;
        const cfg = factory.getEmbeddingGemma2Config(self.enc.?.session).?;
        var best: ?copy.Evidence = null;
        while (t.inspected < 5) {
            const start = t.inspected;
            const n: usize = @min(2, 5 - start);
            var group: [3][]const u8 = undefined;
            group[0] = texts[0];
            @memcpy(group[1..][0..n], texts[start + 1 ..][0..n]);
            var rows: [3 * 768]f32 = undefined;
            @memcpy(rows[0..768], vectors[0..768]);
            @memcpy(rows[768..][0 .. n * 768], vectors[(start + 1) * 768 ..][0 .. n * 768]);
            var ev = try copy.select(tmp, self.io, self.loaded.?, self.sp.?, &self.enc.?.cb, cfg, group[0 .. n + 1], rows[0 .. (n + 1) * 768]);
            ev.document += start;
            t.note(ev, n);
            // Adaptive search stops at the first span that beats no answer.
            // Keep the usual learned gate as an additional lower bound.
            if (t.mode == .adaptive) {
                ev.threshold = @max(0, ev.threshold);
                ev.open = ev.open and ev.margin > 0;
                if (ev.open) return ev;
            }
            if (best == null or ev.margin > best.?.margin) best = ev;
        }
        return best.?;
    }
};

// Local experiment only. Rank once per question, then reuse exactly the same
// nested prefixes. Never reuse decoder KV, reader outputs or span features.
const TrialMode = enum { rag, pooled, copy, top5, adaptive, window };
const Trial = struct {
    mode: TrialMode,
    count: usize,
    block: usize = 1024,
};
const ScaleInput = union(enum) { prepare: Request, run: Trial, load_window: struct { path: []const u8, sha256: []const u8, span_weight: f64 = 0 } };
const Ranked = struct {
    request: Request,
    vectors: []const f32,
    indices: []const usize,

    fn init(tmp: std.mem.Allocator, runner: Runner, input: Request) !Ranked {
        const docs = input.documents;
        if (docs.len == 0 or docs.len > 1024) return error.BadDocumentCount;
        const q = std.mem.trim(u8, input.question, " \r\t\n");
        const texts = try std.mem.concat(tmp, []const u8, &.{ &.{q}, docs });
        const raw = try encode(runner.sp.?, runner.enc.?, texts);
        defer a.free(raw);
        const indices = try tmp.alloc(usize, docs.len);
        const scores = try tmp.alloc(f64, docs.len);
        for (indices, scores, 0..) |*idx, *score, i| {
            idx.* = i;
            score.* = 0;
            for (raw[0..768], raw[(i + 1) * 768 ..][0..768]) |x, y| score.* += @as(f64, x) * y;
            if (!std.math.isFinite(score.*)) return error.InvalidMemorillaInput;
        }
        std.mem.sort(usize, indices, scores, struct {
            fn before(sim: []const f64, i: usize, j: usize) bool {
                return sim[i] > sim[j] or (sim[i] == sim[j] and i < j);
            }
        }.before);
        const sorted = try tmp.alloc([]const u8, docs.len);
        const rows = try tmp.alloc(f32, raw.len);
        @memcpy(rows[0..768], raw[0..768]);
        for (indices, sorted, 1..) |idx, *doc, i| {
            doc.* = try tmp.dupe(u8, docs[idx]);
            @memcpy(rows[i * 768 ..][0..768], raw[(idx + 1) * 768 ..][0..768]);
        }
        return .{ .request = .{ .question = try tmp.dupe(u8, q), .documents = sorted }, .vectors = rows, .indices = indices };
    }

    fn measure(self: Ranked, tmp: std.mem.Allocator, runner: Runner, trial: Trial) ![]const u8 {
        if (trial.count == 0 or trial.count > self.indices.len or trial.block < 128 or trial.block > 16384) return error.InvalidArgument;
        var selected = runner;
        if (trial.mode == .pooled or trial.mode == .rag) selected.loaded = null;
        if (trial.mode == .rag) {
            selected.qa.?.soft = null;
            selected.enc = null;
        }
        const req = Request{ .question = self.request.question, .documents = self.request.documents[0..trial.count] };
        const rows = if (trial.mode == .rag) null else self.vectors[0 .. (trial.count + 1) * 768];
        var timer = Timing{ .io = runner.io, .start = std.Io.Timestamp.now(runner.io, .awake), .block = trial.block, .mode = trial.mode };
        const result = try selected.answerFromMemory(tmp, req, rows, &timer);
        const elapsed = timer.elapsed();
        // Return IDs for independent validation, outside the timed interval.
        return std.json.Stringify.valueAlloc(tmp, .{
            .first_us = timer.first_us,
            .total_us = elapsed,
            .inspected = timer.inspected,
            .passes = timer.passes[0..timer.pass_count],
            .answer = result.answer,
            .prompt_ids = result.prompt_ids,
            .generated_ids = result.generated_ids,
            .evidence = result.evidence,
        }, .{ .emit_null_optional_fields = false });
    }
};

fn scale(base: Runner) !void {
    var runner = base;
    var models = std.heap.ArenaAllocator.init(a);
    defer models.deinit();
    var window: copy.WindowRanker = undefined;
    if (runner.qa == null or runner.qa.?.soft == null or runner.loaded == null or runner.policy != .learned) return error.ExpectedCopyRunner;
    var cache = std.heap.ArenaAllocator.init(a);
    defer cache.deinit();
    var ranked: ?Ranked = null;
    const buf = try a.alloc(u8, 4 * 1024 * 1024);
    defer a.free(buf);
    var stdin = std.Io.File.stdin().readerStreaming(runner.io, buf);
    while (try stdin.interface.takeDelimiter('\n')) |line| {
        var scratch = std.heap.ArenaAllocator.init(a);
        defer scratch.deinit();
        const tmp = scratch.allocator();
        const request = try std.json.parseFromSliceLeaky(ScaleInput, tmp, line, .{});
        const output = switch (request) {
            .load_window => |spec| blk: {
                if (runner.window_ranker != null) return error.DuplicateWindowModel;
                window = try copy.WindowRanker.load(models.allocator(), spec.path, spec.sha256, spec.span_weight);
                runner.window_ranker = &window;
                break :blk "{\"loaded\":true}";
            },
            .prepare => |input| blk: {
                _ = cache.reset(.free_all);
                ranked = try Ranked.init(cache.allocator(), runner, input);
                break :blk try std.json.Stringify.valueAlloc(tmp, .{ .indices = ranked.?.indices }, .{});
            },
            .run => |trial| try (ranked orelse return error.MissingVectors).measure(tmp, runner, trial),
        };
        try writeLine(runner.io, output);
    }
}
