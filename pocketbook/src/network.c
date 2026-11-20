#include "network.h"
#include <curl/curl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
static size_t receive(char *p, size_t size, size_t count, void *ctx) {
    Request *r = ctx;
    if (size && count > PB_RESPONSE_LIMIT / size) return 0;
    size_t n = size * count;
    return buffer_append(&r->response, p, n, PB_RESPONSE_LIMIT) ? n : 0;
}
static size_t header(char *p, size_t size, size_t count, void *ctx) {
    Request *r = ctx; size_t n = size * count;
    const char *key = "X-Generation-ID:"; size_t k = strlen(key);
    if (n > k && !strncasecmp(p, key, k)) {
        size_t i = k, j = 0;
        while (i < n && (p[i] == ' ' || p[i] == '\t')) i++;
        while (i < n && j + 1 < sizeof(r->generation) && p[i] != '\r' && p[i] != '\n') r->generation[j++] = p[i++];
        r->generation[j] = 0;
    }
    return n;
}
void network_perform(Request *r) {
    CURL *curl = curl_easy_init();
    if (!curl) { r->transport_error = 1; snprintf(r->error, sizeof(r->error), "Cannot initialize network client."); return; }
    char url[2600]; snprintf(url, sizeof(url), "%s%s", r->server, r->path);
    struct curl_slist *headers = NULL;
    char *auth = token_header(r->token);
    if (!auth) { curl_easy_cleanup(curl); r->transport_error = 1; return; }
    headers = curl_slist_append(headers, auth); free(auth);
    headers = curl_slist_append(headers, "Content-Type: application/json");
    headers = curl_slist_append(headers, "Accept: application/json, application/x-ndjson");
    headers = curl_slist_append(headers, "Expect:");
    curl_easy_setopt(curl, CURLOPT_URL, url);
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_CUSTOMREQUEST, r->method);
    if (r->body) curl_easy_setopt(curl, CURLOPT_POSTFIELDS, r->body);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, receive);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, r);
    curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION, header);
    curl_easy_setopt(curl, CURLOPT_HEADERDATA, r);
    curl_easy_setopt(curl, CURLOPT_ERRORBUFFER, r->error);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 8L);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, r->streaming ? 4L : 20L);
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 0L);
    curl_easy_setopt(curl, CURLOPT_SSL_VERIFYPEER, 1L);
    curl_easy_setopt(curl, CURLOPT_SSL_VERIFYHOST, 2L);
    curl_easy_setopt(curl, CURLOPT_PROTOCOLS, CURLPROTO_HTTP | CURLPROTO_HTTPS);
    curl_easy_setopt(curl, CURLOPT_USERAGENT, "OllamaChat-PocketBook/1.0");
    CURLcode code = curl_easy_perform(curl);
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &r->status);
    /* Timed detach from a stream is deliberate. Requests are NEVER resent. */
    r->transport_error = code != CURLE_OK && !(r->streaming && code == CURLE_OPERATION_TIMEDOUT && r->status == 200);
    if (r->transport_error && !r->error[0]) snprintf(r->error, sizeof(r->error), "%s", curl_easy_strerror(code));
    if (!r->transport_error) r->error[0] = 0;
    curl_slist_free_all(headers); curl_easy_cleanup(curl);
}
void request_free(Request *r) { if (!r) return; free(r->body); buffer_free(&r->response); memset(r->token, 0, sizeof(r->token)); free(r); }
