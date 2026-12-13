// Log lines go to stderr, flushed per line, in llama.cpp's "<func>: text" shape (machine reads its buffer lines).
// Never log prompt or response text.
#pragma once
#include <cstdarg>
#include <cstdio>

inline void logf(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
    fflush(stderr);
}
