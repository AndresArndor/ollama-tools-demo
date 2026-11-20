#ifndef OLLAMA_POCKETBOOK_PROTOCOL_H
#define OLLAMA_POCKETBOOK_PROTOCOL_H
#include <stddef.h>
#include "cJSON.h"
#define PB_TEXT_LIMIT (1024 * 1024)
#define PB_RESPONSE_LIMIT (8 * 1024 * 1024)
typedef struct { char *data; size_t len, cap; } Buffer;
typedef struct {
    long cursor;
    int terminal, success;
    int context_used, context_tokens, context_estimated, generated_tokens, prompt_tokens, metrics_received;
    double elapsed_seconds, generation_rate;
    char *answer, *thinking, *tools;
    char status[512], context_id[80];
} Stream;
int buffer_append(Buffer *, const char *, size_t, size_t);
void buffer_free(Buffer *);
const char *json_string(const cJSON *, const char *);
int json_bool(const cJSON *, const char *);
int normalize_server(const char *, char *, size_t);
char *token_header(const char *);
char *url_component(const char *);
void stream_reset(Stream *);
int stream_event(Stream *, const cJSON *);
char *chat_transcript(const cJSON *, int);
#endif
