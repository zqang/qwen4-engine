// Chat front end (PLAN.md §3.9): output parser, chat template port, request mapping.
#pragma once
#include <stdexcept>
#include <string>
#include <vector>

#include "json.hpp"

struct ToolCall {
    std::string name, arguments;  // arguments: JSON object text, keys in the order the model wrote them
};

struct ChatMsg {
    std::string reasoning, content;
    std::vector<ToolCall> tool_calls;
    bool ok = true;  // false: a final parse that did not match (the rest of the text is in content)
};

// Parses generated text the way llama.cpp b13171's Qwen3-Coder PEG parser does (common/parsers/qwen3-coder.cpp):
//   think_open  the prompt ended with "<think>" (thinking on): text up to "\n</think>", "</think>" or "<tool_call>"
//               is reasoning; otherwise the prompt ended with "<think></think>" and everything is content
//   tools       the request's tools when tool_choice is not "none" (else null): content stops before
//               "\n\n<tool_call>", "\n<tool_call>" or "<tool_call>", then the calls follow, typed by each schema
//   partial     streaming: hold back text that may be the start of a closing tag; emit only finished tool calls
ChatMsg parse_output(const std::string& text, bool think_open, const nlohmann::ordered_json& tools, bool partial);

// raise_exception() in the template, or a request the template cannot render.
struct TemplateError : std::runtime_error { using std::runtime_error::runtime_error; };

// The Qwen4 GGUF chat template. messages and tools as llama-server hands them to its jinja engine (after its
// workarounds); vars holds enable_thinking, reasoning_effort, preserve_thinking (absent or null = unset).
std::string render_template(const nlohmann::ordered_json& messages, const nlohmann::ordered_json& tools,
                            const nlohmann::ordered_json& vars, bool add_generation_prompt);

struct ChatRequest {
    std::string prompt;
    bool think_open = false;            // generation starts inside <think> (thinking on, or continuing reasoning)
    nlohmann::ordered_json tools;       // normalized tools (empty array: none)
    enum { AUTO, NONE, REQUIRED } tool_choice = AUTO;
    std::vector<std::string> allowed;   // tool_choice naming one function
    bool parallel = true;
    std::vector<std::string> stop;
};

// llama-server b13171's /v1/chat/completions request mapping for this template. Throws std::invalid_argument (400),
// TemplateError (the template raised) or std::runtime_error, with llama-server's messages.
ChatRequest map_chat_request(const nlohmann::ordered_json& body, const nlohmann::ordered_json& cli_kwargs, bool enable_thinking_default);
