// Front-end self-check (no model, no GPU): sampler chain, output parser, tool-call grammar.
//   Mac:     clang++ -std=c++17 -O1 -Isrc -Ivendor tests/front_check.cpp src/chat.cpp src/grammar.cpp -o build/front_check && build/front_check
//   desktop: nmake build\front_check.exe && build\front_check.exe
#include <cassert>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <map>
#include <random>

#include "chat.h"
#include "grammar.h"
#include "sampler.h"

using ojson = nlohmann::ordered_json;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)

static void sampler_checks() {
    std::vector<float> l = {1.0f, 3.0f, 2.0f, 0.5f, 2.9f};
    SampleParams g; g.temp = 0.0f;
    CHECK(Sampler(g).sample(l.data(), 5) == 1);  // greedy
    g.repeat = 2.0f;  // penalties: 3.0 -> 1.5, so 2.9 wins
    Sampler sg(g); sg.accept(1);
    CHECK(sg.sample(l.data(), 5) == 4);
    // top_k 2 at temperature 1: only ids 1 and 4, in proportion exp(3):exp(2.9)
    SampleParams p; p.top_k = 2; p.top_p = 1.0f; p.min_p = 0.0f; p.seed = 7;
    Sampler s(p);
    std::map<int, int> n;
    for (int i = 0; i < 20000; i++) n[s.sample(l.data(), 5)]++;
    CHECK(n.size() == 2 && n.count(1) && n.count(4));
    const double want = std::exp(3.0) / (std::exp(3.0) + std::exp(2.9));
    CHECK(std::fabs(n[1] / 20000.0 - want) < 0.015);
    // top_p 0.5 keeps only the top token here (p(3.0) = 0.36 < 0.5, + p(2.9) reaches it: two tokens)
    p.top_k = 0; p.top_p = 0.5f;
    Sampler s2(p); n.clear();
    for (int i = 0; i < 2000; i++) n[s2.sample(l.data(), 5)]++;
    CHECK(n.size() == 2 && n.count(1) && n.count(4));
    // min_p 0.95 relative to the max keeps 3.0 only (2.9 is exp(-0.1) = 0.905 of it)
    p.top_p = 1.0f; p.min_p = 0.95f;
    Sampler s3(p); n.clear();
    for (int i = 0; i < 200; i++) n[s3.sample(l.data(), 5)]++;
    CHECK(n.size() == 1 && n.count(1));
    // mask: grammar resample
    std::vector<uint8_t> allow = {1, 0, 1, 0, 0};
    CHECK(Sampler(g).sample(l.data(), 5, allow.data()) == 2);
    // sample_cand from the top 64 picks what sample picks from all logits (same seed, same draws); -1 when it cannot
    std::mt19937 rr(5);
    std::normal_distribution<float> nd(0.f, 3.f);
    std::vector<float> big(5000);
    for (auto& v : big) v = nd(rr);
    std::vector<int> ix(big.size());
    for (size_t i = 0; i < ix.size(); i++) ix[i] = (int)i;
    std::partial_sort(ix.begin(), ix.begin() + 64, ix.end(), [&](int a, int b) { return big[a] > big[b]; });
    std::vector<float> tl(64);
    for (int i = 0; i < 64; i++) tl[i] = big[ix[i]];
    SampleParams cp[3];
    cp[1].temp = 0.f;
    cp[2].repeat = 1.3f; cp[2].present = 0.5f; cp[2].top_k = 40; cp[2].top_p = 1.f; cp[2].min_p = 0.f;
    for (auto& q : cp) {
        q.seed = 11;
        Sampler a(q), b(q);
        for (int k = 0; k < 6; k++) { a.accept(ix[k]); b.accept(ix[k]); }  // penalties lower some of the top
        for (int i = 0; i < 300; i++) CHECK(a.sample(big.data(), (int)big.size()) == b.sample_cand(tl.data(), ix.data(), 64, tl[63]));
    }
    SampleParams q0; q0.top_k = 0;
    CHECK(Sampler(q0).sample_cand(tl.data(), ix.data(), 64, tl[63]) == -1);
    q0.top_k = 64; q0.repeat = 5.f;
    Sampler qp(q0); qp.accept(ix[0]);
    CHECK(qp.sample_cand(tl.data(), ix.data(), 64, tl[63]) == -1);  // the penalised top one falls under the floor
}

static void parser_checks() {
    const ojson none;
    ChatMsg m = parse_output("\nI think.\n</think>Hello!", true, none, false);
    CHECK(m.reasoning == "I think." && m.content == "Hello!" && m.tool_calls.empty());
    m = parse_output("I think.</think>\n\nHello!", true, none, false);
    CHECK(m.reasoning == "I think." && m.content == "Hello!");
    m = parse_output("Hello!\n", false, none, false);
    CHECK(m.reasoning.empty() && m.content == "Hello!\n");
    m = parse_output("partial reasoning </thi", true, none, true);  // streaming holds back a possible "</think>"
    CHECK(m.reasoning == "partial reasoning ");
    const ojson tools = ojson::parse(R"([{"type":"function","function":{"name":"get_weather","parameters":{"type":"object",
        "properties":{"city":{"type":"string"},"days":{"type":"integer"},"opts":{"type":["object","string"]}},"required":["city"]}}},
        {"type":"function","function":{"name":"get","parameters":{"type":"object","properties":{}}}}])");
    const std::string call = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis, \"FR\"\n</parameter>\n"
                             "<parameter=days>\n3\n</parameter>\n<parameter=opts>\n{\"u\": 1}\n</parameter>\n</function>\n</tool_call>";
    m = parse_output("Let me look.</think>Checking.\n\n" + call, true, tools, false);
    CHECK(m.ok && m.reasoning == "Let me look." && m.content == "Checking." && m.tool_calls.size() == 1);
    CHECK(m.tool_calls[0].name == "get_weather");
    CHECK(m.tool_calls[0].arguments == "{\"city\":\"Paris, \\\"FR\\\"\",\"days\":3,\"opts\":{\"u\": 1}}");
    m = parse_output("x</think>" + call + "\n" + "<tool_call>\n<function=get>\n</function>\n</tool_call>\n", true, tools, false);
    CHECK(m.ok && m.content.empty() && m.tool_calls.size() == 2 && m.tool_calls[1].name == "get" && m.tool_calls[1].arguments == "{}");
    m = parse_output("x</think>Checking.\n\n<tool_call>\n<function=get_wea", true, tools, true);  // unfinished call: not emitted
    CHECK(m.content == "Checking." && m.tool_calls.empty());
    m = parse_output("x</think>Checking.\n", true, tools, true);  // "\n" may start "\n<tool_call>"
    CHECK(m.content == "Checking.");
    m = parse_output("</think>a <tool_call>\n<function=nope>\n</function>\n</tool_call>", true, tools, false);
    CHECK(!m.ok && m.tool_calls.empty());
    // opts given as a plain string (not JSON) falls back to the string alternative
    m = parse_output("</think><tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n<parameter=opts>\nmetric\n"
                     "</parameter>\n</function>\n</tool_call>", true, tools, false);
    CHECK(m.ok && m.tool_calls.size() == 1 && m.tool_calls[0].arguments == "{\"city\":\"Rome\",\"opts\":\"metric\"}");
}

// Feeds text one byte per "token" (text tokens), returns false at the first byte the grammar refuses.
static bool feed_text(ToolGrammar& g, const std::string& t) {
    for (char c : t) {
        const std::string piece(1, c);
        if (!g.allows(1, piece, false)) return false;
        g.accept(1, piece);
    }
    return true;
}

static void grammar_checks() {
    const int OPEN = 248058, CLOSE = 248059, EOG = 248046;
    const ojson tools = ojson::parse(R"([{"type":"function","function":{"name":"get_weather","parameters":{"type":"object",
        "properties":{"city":{"type":"string"},"days":{"type":"integer"},"opts":{"type":["object","string"]}},"required":["city","days"]}}},
        {"type":"function","function":{"name":"get","parameters":{"type":"object","properties":{}}}}])");
    {
        ToolGrammar g(tools, false, false, OPEN, CLOSE);
        CHECK(g.allows(EOG, "", true));                           // before the trigger anything goes, EOG too
        CHECK(feed_text(g, "Thinking about <function=x> freely.</think>Sure."));
        CHECK(g.allows(OPEN, "<tool_call>", false));
        CHECK(!g.allows(5, "", false));                           // an empty piece never matches
        g.accept(OPEN, "<tool_call>");
        CHECK(!g.allows(EOG, "", true));
        CHECK(!g.allows(1, "\n<function=bogus", false));
        CHECK(g.allows(1, "\n<function=get", false));            // a prefix of both names
        CHECK(feed_text(g, "\n<function=get_weather>\n"));
        CHECK(!g.allows(1, "</function>", false));                // required city and days missing
        CHECK(!g.allows(1, "<parameter=opts>", false));           // optional before the required ones
        CHECK(feed_text(g, "<parameter=days>\n"));
        CHECK(!g.allows(1, "x", false));                          // integer: JSON only
        CHECK(feed_text(g, "12\n</parameter>\n<parameter=city>\nNew York\n</parameter>\n"));
        CHECK(!g.allows(1, "<parameter=city>", false));           // a required parameter only once
        CHECK(feed_text(g, "<parameter=opts>\n{\"u\": [1, 2.5e3, true, null, \"a\\n\"]}\n</parameter>\n"));
        CHECK(feed_text(g, "</function>\n"));
        CHECK(!g.allows(1, "x", false));                          // only the </tool_call> token now
        CHECK(!g.allows(EOG, "", true));
        CHECK(g.allows(CLOSE, "</tool_call>", false));
        g.accept(CLOSE, "</tool_call>");
        CHECK(feed_text(g, "\n"));
        CHECK(g.allows(EOG, "", true));
        CHECK(!g.allows(OPEN, "<tool_call>", false));             // parallel_tool_calls off
    }
    {
        ToolGrammar g(tools, true, false, OPEN, CLOSE);
        g.accept(OPEN, "<tool_call>");
        CHECK(feed_text(g, "\n<function=get>\n</function>\n"));
        g.accept(CLOSE, "</tool_call>");
        CHECK(g.allows(OPEN, "<tool_call>", false));
        g.accept(OPEN, "<tool_call>");
        CHECK(feed_text(g, "\n<function=get_weather>\n<parameter=city>\n\n</parameter>\n"));  // empty string written as "\n"
        CHECK(feed_text(g, "<parameter=days>\n-0.5\n</parameter>\n<parameter=opts>\nmetric units\n</parameter>\n"));
        CHECK(feed_text(g, "</function>\n"));
        g.accept(CLOSE, "</tool_call>");
        CHECK(g.allows(EOG, "", true));
    }
    {
        ToolGrammar g(tools, false, true, OPEN, CLOSE);           // tool_choice required
        CHECK(!g.allows(EOG, "", true));
    }
}

// tests/golden/chat_template.json (tools/chat_goldens.py): each llama-server /apply-template answer, prompt or error.
static void template_goldens(const char* path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { printf("template goldens: %s missing, skipped\n", path); return; }
    std::stringstream ss;
    ss << f.rdbuf();
    const ojson g = ojson::parse(ss.str());
    ojson cli = ojson::object();  // --chat-template-kwargs from the golden server's command line
    const ojson args = g.value("server_args", ojson::array());
    for (size_t i = 0; i + 1 < args.size(); i++)
        if (args[i] == "--chat-template-kwargs") cli = ojson::parse(args[i + 1].get<std::string>());
    int n = 0, bad_n = 0;
    for (const auto& c : g["cases"]) {
        const ojson& want = c["response"];
        std::string got, err;
        int status = 200;
        try {
            got = map_chat_request(c["request"], cli, true).prompt;
        } catch (const std::invalid_argument& e) { status = 400; err = e.what(); }
        catch (const std::exception& e) { status = 500; err = e.what(); }
        n++;
        const bool ok = c["status"] == 200 ? status == 200 && got == want.value("prompt", "")
                                           : status == c["status"].get<int>() && err == want["error"].value("message", "");
        if (!ok) {
            bad_n++;
            printf("FAIL template golden %s: want %d %s\n  got %d %s\n", c["name"].get<std::string>().c_str(), c["status"].get<int>(),
                   (c["status"] == 200 ? ojson(want.value("prompt", "")) : want["error"]["message"]).dump().c_str(), status,
                   ojson(status == 200 ? got : err).dump().c_str());
        }
    }
    printf("template goldens %s: %d of %d equal\n", path, n - bad_n, n);
    fails += bad_n;
}

int main(int argc, char** argv) {
    if (argc > 1)
        for (int i = 1; i < argc; i++) template_goldens(argv[i]);
    else
        for (const char* f : {"tests/golden/chat_template.json", "tests/golden/chat_template_nothink.json"}) template_goldens(f);
    grammar_checks();
    sampler_checks();
    parser_checks();
    printf(fails ? "front_check: FAIL (%d)\n" : "front_check: PASS\n", fails);
    return fails ? 1 : 0;
}
