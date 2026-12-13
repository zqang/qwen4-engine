// Tool-call grammar for Qwen4's Qwen3-Coder format (PLAN.md 3.9), equal in language to the grammar llama.cpp b13171
// builds from common/parsers/qwen3-coder.cpp for tool_choice "auto" (peg-parser.cpp build_grammar, lazy + scanning):
// any output until the <tool_call> token, then
//   "\n<function=NAME>\n" (one of the tools) ARGS "</function>\n" <</tool_call>> space ( <<tool_call>> "\n" ... )*
// ARGS: every required parameter once in any order, then optional ones (repeats allowed); a value is
//   string or mixed type: ["\n"] text without "\n</parameter>\n", then "\n</parameter>\n"
//   other types: "\n" JSON "\n</parameter>\n" (v1: generic JSON, not the schema's own grammar)
// End of generation is allowed before the trigger and after a finished call. <tool_call> and </tool_call> match only
// as tokens (llama-grammar "opaque" tokens); every other token matches by its text, and an empty piece never matches.
// tool_choice "required": as "auto" but end of generation needs one finished call first.
#pragma once
#include <string>
#include <vector>

#include "json.hpp"

class ToolGrammar {
public:
    ToolGrammar(const nlohmann::ordered_json& tools, bool parallel, bool required, int tok_open, int tok_close);
    // Would accepting this token keep the grammar alive? piece = the token's text (llama token_to_piece, special).
    bool allows(int tok, const std::string& piece, bool is_eog) const;
    void accept(int tok, const std::string& piece);
    bool triggered() const { return triggered_; }

    struct Alt {  // one live parse
        enum : uint8_t { FREE, LIT, STR, JSON, WANT_CLOSE_TOK, AFTER_CALL } mode = FREE;
        enum : uint8_t { T_HEADER, T_VALUE, T_STR, T_JSON, T_PARAM_DONE, T_FN_CLOSE } then = T_HEADER;  // after LIT
        std::string lit;
        int li = 0, fn = -1, p = -1, ck = 0;
        uint64_t req = 0;
        // JSON
        enum : uint8_t { J_VALUE, J_STR, J_ESC, J_U, J_NEG, J_ZERO, J_INT, J_DOT, J_FRAC, J_E, J_ESIGN, J_EXP, J_WORD, J_AFTER,
                         J_KEY_OR_END, J_KEY, J_COLON, J_VAL_OR_END } jst = J_VALUE;
        std::string jstack, jword;
        int ju = 0, jwi = 0;
        bool jkey = false;
        std::string key() const {
            return std::to_string(mode) + "|" + std::to_string(then) + "|" + lit + "|" + std::to_string(li) + "|" + std::to_string(fn) + "|" +
                   std::to_string(p) + "|" + std::to_string(ck) + "|" + std::to_string(req) + "|" + std::to_string(jst) + "|" + jstack + "|" +
                   jword + "|" + std::to_string(ju) + "|" + std::to_string(jwi) + "|" + std::to_string(jkey);
        }
    };

private:
    struct Fn { std::string name; std::vector<std::string> pnames; std::vector<bool> is_str, required; int n_req = 0; };
    std::vector<Fn> fns_;
    bool parallel_, required_, triggered_ = false;
    int tok_open_, tok_close_;
    std::vector<Alt> alts_;

    void step_char(const std::vector<Alt>& in, unsigned char c, std::vector<Alt>& out) const;
    void enter_args(const Alt& a, std::vector<Alt>& out) const;  // expand an "args position" into literal alternatives
    bool feed(std::vector<Alt>& alts, int tok, const std::string& piece) const;
    bool accepting(const std::vector<Alt>& alts) const;
};
