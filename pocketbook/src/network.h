#ifndef OLLAMA_POCKETBOOK_NETWORK_H
#define OLLAMA_POCKETBOOK_NETWORK_H
#include "protocol.h"
typedef struct {
    int kind, streaming;
    char server[512], token[4097], path[2048], method[12];
    char *body;
    Buffer response;
    char generation[80], error[256];
    long status;
    int transport_error;
} Request;
void network_perform(Request *);
void request_free(Request *);
#endif
