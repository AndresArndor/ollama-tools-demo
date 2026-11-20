#include "protocol.h"
#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int buffer_append(Buffer *b, const char *s, size_t n, size_t limit) {
    if (n > limit || b->len > limit - n) return 0;
    if (b->len + n + 1 > b->cap) {
        size_t cap = (b->len + n + 1) * 2;
        char *p = realloc(b->data, cap);
        if (!p) return 0;
        b->data = p; b->cap = cap;
    }
    memcpy(b->data + b->len, s, n); b->len += n; b->data[b->len] = 0;
    return 1;
}
void buffer_free(Buffer *b) { free(b->data); memset(b, 0, sizeof(*b)); }
const char *json_string(const cJSON *o, const char *key) {
    const cJSON *v = cJSON_GetObjectItemCaseSensitive(o, key);
    return cJSON_IsString(v) ? v->valuestring : "";
}
int json_bool(const cJSON *o, const char *key) { return cJSON_IsTrue(cJSON_GetObjectItemCaseSensitive(o, key)); }
int normalize_server(const char *input, char *out, size_t size) {
    if (!input || strlen(input) + 1 > size) return 0;
    const char *host;
    if (!strncmp(input, "http://", 7)) host = input + 7;
    else if (!strncmp(input, "https://", 8)) host = input + 8;
    else return 0;
    if (!*host || *host == '/' || *host == ':') return 0;
    for (const unsigned char *p = (const unsigned char *)host; *p; p++)
        if (*p <= 32 || *p >= 127 || strchr("@?#\\", *p)) return 0;
    const char *slash = strchr(host, '/');
    if (slash && slash[1]) return 0; /* server API lives at the origin root */
    size_t n = strlen(input);
    while (n && input[n - 1] == '/') n--;
    if (n == (size_t)(host - input)) return 0;
    memcpy(out, input, n); out[n] = 0;
    return 1;
}
char *token_header(const char *token) {
    static const char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t n = strlen(token), prefix = strlen("X-Ollama-Token: ");
    if (n > 4096) return NULL;
    char *out = malloc(prefix + ((n + 2) / 3) * 4 + 1);
    if (!out) return NULL;
    memcpy(out, "X-Ollama-Token: ", prefix);
    size_t j = prefix;
    for (size_t i = 0; i < n; i += 3) {
        uint32_t v = (uint32_t)(unsigned char)token[i] << 16;
        if (i + 1 < n) v |= (uint32_t)(unsigned char)token[i+1] << 8;
        if (i + 2 < n) v |= (unsigned char)token[i+2];
        out[j++] = alphabet[(v >> 18) & 63]; out[j++] = alphabet[(v >> 12) & 63];
        out[j++] = i + 1 < n ? alphabet[(v >> 6) & 63] : '=';
        out[j++] = i + 2 < n ? alphabet[v & 63] : '=';
    }
    out[j] = 0; return out;
}
char *url_component(const char *s) {
    size_t n = strlen(s);
    if (n > 65536) return NULL;
    char *out = malloc(n * 3 + 1), *p = out;
    if (!out) return NULL;
    for (const unsigned char *q = (const unsigned char *)s; *q; q++) {
        if (isalnum(*q) || strchr("-._~", *q)) *p++ = (char)*q;
        else { sprintf(p, "%%%02X", *q); p += 3; }
    }
    *p = 0; return out;
}
static void replace(char **p, const char *s) { char *n = strdup(s); if (n) { free(*p); *p = n; } }
static int append_text(char **dst, const char *s) {
    size_t a = *dst ? strlen(*dst) : 0, b = strlen(s);
    if (a + b > PB_TEXT_LIMIT) return 0;
    char *p = realloc(*dst, a + b + 1);
    if (!p) return 0;
    memcpy(p + a, s, b + 1); *dst = p; return 1;
}
void stream_reset(Stream *s) { free(s->answer); free(s->thinking); free(s->tools); memset(s, 0, sizeof(*s)); }
int stream_event(Stream *s, const cJSON *event) {
    const cJSON *id = cJSON_GetObjectItemCaseSensitive(event, "id");
    long cursor = cJSON_IsNumber(id) ? (long)id->valuedouble : 0;
    if (cursor && cursor <= s->cursor) return 0;
    const char *type = json_string(event, "type");
    const cJSON *data = cJSON_GetObjectItemCaseSensitive(event, "data");
    const char *text = cJSON_IsString(data) ? data->valuestring : "";
    if (!strcmp(type, "content") || !strcmp(type, "thinking")) {
        if (!append_text(!strcmp(type, "content") ? &s->answer : &s->thinking, text)) {
            snprintf(s->status, sizeof(s->status), "Display limit reached. Reconnect after completion to read saved output.");
            return -1; /* never advance cursor past discarded content */
        }
        snprintf(s->status, sizeof(s->status), "%s", !strcmp(type, "content") ? "Writing answer..." : "Thinking...");
    } else if (!strcmp(type, "generation_restart")) {
        free(s->answer); s->answer = NULL; free(s->thinking); s->thinking = NULL;
        snprintf(s->status, sizeof(s->status), "Generation recovery...");
    } else if (!strcmp(type, "tool")) {
        append_text(&s->tools, json_string(data, "preview")); append_text(&s->tools, "\n\n");
    } else if (!strcmp(type, "context_usage") || !strcmp(type, "context_required")) {
        const cJSON *used=cJSON_GetObjectItemCaseSensitive(data,"used_tokens"),*limit=cJSON_GetObjectItemCaseSensitive(data,"context_tokens");
        if(cJSON_IsNumber(used)&&used->valuedouble>=0&&used->valuedouble<=2147483647)s->context_used=used->valueint;
        if(cJSON_IsNumber(limit)&&limit->valuedouble>0&&limit->valuedouble<=2147483647)s->context_tokens=limit->valueint;
        s->context_estimated=json_bool(data,"estimated");
        if (!strcmp(type,"context_required")) {
        snprintf(s->context_id, sizeof(s->context_id), "%s", json_string(data, "request_id"));
        snprintf(s->status, sizeof(s->status), "Context full: use Options to expand, or Stop.");
        }
    } else if (!strcmp(type,"metrics")) {
        const cJSON *v=cJSON_GetObjectItemCaseSensitive(data,"generated_tokens");s->generated_tokens=cJSON_IsNumber(v)?v->valueint:0;
        v=cJSON_GetObjectItemCaseSensitive(data,"prompt_tokens");s->prompt_tokens=cJSON_IsNumber(v)?v->valueint:0;
        v=cJSON_GetObjectItemCaseSensitive(data,"elapsed_seconds");s->elapsed_seconds=cJSON_IsNumber(v)?v->valuedouble:0;
        v=cJSON_GetObjectItemCaseSensitive(data,"generation_tokens_per_second");s->generation_rate=cJSON_IsNumber(v)?v->valuedouble:0;s->metrics_received=1;
    } else if (!strcmp(type, "context_resolved")) {
        s->context_id[0] = 0;
    } else if (!strcmp(type, "status")) {
        const char *message=json_string(data,"message");
        if(!strcmp(message,"coding_recovery"))message="Recovering workspace action...";
        else if(!strcmp(message,"routing_tools"))message="Choosing a tool...";
        else if(!strcmp(message,"routed_tool"))message="Using selected tool...";
        snprintf(s->status, sizeof(s->status), "%s", message);
    } else if (!strcmp(type, "done") || !strcmp(type, "cancelled") || !strcmp(type, "error")) {
        s->terminal = 1; s->success = !strcmp(type, "done") && json_bool(data, "success");
        const cJSON *a = cJSON_GetObjectItemCaseSensitive(data, "answer");
        if (cJSON_IsString(a)) replace(&s->answer, a->valuestring);
        snprintf(s->status, sizeof(s->status), "%s", s->success ? "Completed" : json_string(data, "message"));
        if (!s->status[0]) snprintf(s->status, sizeof(s->status), "Incomplete attempt saved. Retry is available.");
    }
    if (cursor) s->cursor = cursor;
    return strcmp(type, "heartbeat") != 0;
}
static int add(Buffer *b, const char *s) { return buffer_append(b, s, strlen(s), PB_TEXT_LIMIT); }
char *chat_transcript(const cJSON *chat, int thoughts) {
    Buffer b = {0}; const cJSON *turn;
    cJSON_ArrayForEach(turn, cJSON_GetObjectItemCaseSensitive(chat, "turns")) {
        int ok = add(&b, "YOU\n") && add(&b, json_string(turn, "instruction"));
        int images=cJSON_GetArraySize(cJSON_GetObjectItemCaseSensitive(turn,"attachments"));
        if(images){char note[120];snprintf(note,sizeof(note),"\n[%d saved image(s); view in the full web client]",images);ok=ok&&add(&b,note);}
        if (!json_bool(turn, "active_branch")) ok = ok && add(&b, "\n[Alternative attempt]");
        ok = ok && add(&b, "\n\nASSISTANT\n");
        if (thoughts && *json_string(turn, "thinking"))
            ok = ok && add(&b, "THINKING\n") && add(&b, json_string(turn, "thinking")) && add(&b, "\n\nANSWER\n");
        ok = ok && add(&b, json_string(turn, "answer"));
        const cJSON *tool;
        cJSON_ArrayForEach(tool, cJSON_GetObjectItemCaseSensitive(turn, "tool_trace")) {
            ok = ok && add(&b, "\nTOOL: ") && add(&b, json_string(tool, "tool")) && add(&b, " | ") && add(&b, json_string(tool, "status"));
            const cJSON *receipt = cJSON_GetObjectItemCaseSensitive(tool, "workspace");
            if (cJSON_IsObject(receipt)) {
                ok = ok && add(&b, "\n") && add(&b, json_string(receipt, "operation")) && add(&b, " ") && add(&b, json_string(receipt, "path"))
                    && add(&b, "\n") && add(&b, json_string(receipt, "diff")) && add(&b, json_string(receipt, "message"));
            }
        }
        const cJSON *changed;
        cJSON_ArrayForEach(changed, cJSON_GetObjectItemCaseSensitive(turn, "workspace_files_changed"))
            if (cJSON_IsString(changed)) ok = ok && add(&b, "\nCONFIRMED FILE CHANGE: ") && add(&b, changed->valuestring);
        if (!json_bool(turn, "success")) ok = ok && add(&b, "\n[Incomplete] ") && add(&b, json_string(turn, "error"));
        char metrics[320];
        const cJSON *tokens = cJSON_GetObjectItemCaseSensitive(turn, "generated_tokens");
        const cJSON *input=cJSON_GetObjectItemCaseSensitive(turn,"prompt_tokens"),*elapsed=cJSON_GetObjectItemCaseSensitive(turn,"elapsed_seconds");
        snprintf(metrics, sizeof(metrics), "\n[%s | %s | router %s | %s | input %d | output %d | %.1fs]\n\n", json_string(turn, "model"),json_string(turn,"device"),json_bool(turn,"router_disabled")?"Off":"On",json_bool(turn,"coding_mode")?"coding":"normal tools",cJSON_IsNumber(input)?input->valueint:0,cJSON_IsNumber(tokens)?tokens->valueint:0,cJSON_IsNumber(elapsed)?elapsed->valuedouble:0);
        ok = ok && add(&b, metrics);
        if (!ok) { buffer_free(&b); return strdup("This chat exceeds the reader's 1 MiB display limit. Open it in the full web client."); }
    }
    return b.data ? b.data : strdup("Start a conversation with Write, then Send.\n\nThe computer runs the model. Closing this client leaves server work running.");
}
