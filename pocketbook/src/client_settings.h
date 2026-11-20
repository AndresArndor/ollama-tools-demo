#ifndef PB_CLIENT_SETTINGS_H
#define PB_CLIENT_SETTINGS_H
#include "cJSON.h"
typedef struct {
    double temperature;
    int max_output_tokens, max_tool_iterations, timeout;
    char keep_alive[40];
} ClientSettings;
void settings_default(ClientSettings *);
void settings_restore(ClientSettings *, const cJSON *);
cJSON *settings_json(const ClientSettings *);
int settings_edit(ClientSettings *, int field, const char *value);
#endif
