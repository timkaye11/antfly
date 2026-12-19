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

//! A host may opt in by borrowing one already loaded, fixed-policy runner.
//! No model loading, file paths, policy changes or raw evidence over HTTP.
const std = @import("std");
const httpx = @import("httpx");

pub const route = "/gemmarilla/generate";
pub const Request = struct { question: []const u8, documents: []const []const u8 };
pub const Reply = struct { answer: []const u8 };
const max_body = 128 * 1024;

pub const Service = struct {
    context: *const anyopaque,
    infer: *const fn (*const anyopaque, std.mem.Allocator, Request) anyerror!Reply,
    busy: std.atomic.Mutex = .unlocked,

    pub fn handle(self: *Service, ctx: *httpx.Context) anyerror!httpx.Response {
        const body = (try ctx.body()) orelse return invalid(ctx);
        if (body.len > max_body) return ctx.status(413).json(.{ .@"error" = "request_too_large" });
        var parsed = std.json.parseFromSlice(Request, ctx.allocator, body, .{}) catch return invalid(ctx);
        defer parsed.deinit();
        const req = parsed.value;
        if (req.documents.len == 0 or req.documents.len > 8 or req.question.len > 4096) return invalid(ctx);
        for (req.documents) |doc| if (doc.len == 0 or doc.len > 16384) return invalid(ctx);
        // Runner sessions retain mutable device and tokenizer state. Do not
        // queue concurrent callers on a server worker or share a KV cache.
        if (!self.busy.tryLock()) return ctx.status(503).json(.{ .@"error" = "runner_busy", .retryable = true });
        defer self.busy.unlock();
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        const reply = self.infer(self.context, arena.allocator(), req) catch |err| switch (err) {
            error.InvalidQuestion,
            error.InvalidMemorillaInput,
            error.MissingDocument,
            error.EmbeddingInputTooLong,
            error.PromptTooLong,
            error.SpanQuestionTooLong,
            error.InvalidSpanDocumentLength,
            error.InvalidEvidenceToken,
            error.NonLiteralSpan,
            => return invalid(ctx),
            else => {
                std.log.err("Gemmarilla inference failed ({s})", .{@errorName(err)});
                return ctx.status(500).json(.{ .@"error" = "inference_failed" });
            },
        };
        return ctx.json(reply);
    }

    fn invalid(ctx: *httpx.Context) !httpx.Response {
        return ctx.status(400).json(.{ .@"error" = "invalid_request" });
    }

    /// Standalone loopback listener for the local runner. Embedded callers
    /// register the same handler via NodeConfig and inherit node admission.
    pub fn listen(self: *Service, a: std.mem.Allocator, io: std.Io, port: u16) !void {
        var server = httpx.Server.initWithConfig(a, io, .{
            .host = "127.0.0.1",
            .port = port,
            .max_connections = 16,
            .max_request_tasks = 8,
            .max_body_size = max_body,
        });
        defer server.deinit();
        try server.post("/ai/v1" ++ route, httpx.Handler.bind(self, handle));
        try server.listen();
    }
};
